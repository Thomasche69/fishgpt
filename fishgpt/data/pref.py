"""Preference data: chosen/rejected conversation pairs for Stage 4 alignment (SimPO / DPO / APO-zero).

Uses the curated English `no_think` preference mixture from HuggingFaceTB/smoltalk2
(Llama-3.1-Tulu-3-8B preference mixture, ~230k pairs), plus optional local JSONL pairs
(e.g. on-policy rejections or Mac Studio Muse Glimmer pairs via `--extra-jsonl`).

Both sides of a pair are rendered in the exact SmolLM chat format used by Stage 3 SFT:
    <|im_start|>user\n{prompt}<|im_end|>\n
    <|im_start|>assistant\n{reply}<|im_end|>\n

Unlike SFT (which trains on every assistant turn), preference alignment scores ONLY the
final assistant turn and its closing `<|im_end|>` (mask = 1); every earlier turn — including
any earlier assistant turns in a multi-turn prompt — has mask = 0. Both sides must share an
identical prefix, end with an assistant turn, have distinct non-empty final replies, and fit
within `max_seq_len`.

Stored per split ("train", "test"):
    pref/<split>.chosen.tokens.bin     uint16
    pref/<split>.chosen.mask.bin       uint8, 1 on final assistant turn + <|im_end|>
    pref/<split>.chosen.offsets.npy    int64, pair i is tokens[offsets[i]:offsets[i+1]]
    pref/<split>.rejected.tokens.bin   uint16
    pref/<split>.rejected.mask.bin     uint8, 1 on final assistant turn + <|im_end|>
    pref/<split>.rejected.offsets.npy  int64, pair i is tokens[offsets[i]:offsets[i+1]]
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .chat import (
    ROLES,
    BadConversation,
    Rendered,
    _encoded,
    _is_test_row,
    check_think_blocks,
    fetch_smoltalk2_file,
    strip_think_messages,
    with_think_mode,
)
from .hub import Store, append_run_log
from .pretrain import SMOLTALK2_REPO, SMOLTALK2_REVISION
from .tokenizer import IM_END_ID, IM_START_ID, encode, tokenizer_info

SMOLTALK2_PREF_FILES: tuple[str, ...] = tuple(
    f"Preference/llama_3.1_tulu_3_8b_preference_mixture_no_think-{i:05d}-of-00003.parquet"
    for i in range(3)
)


@dataclass
class RenderedPair:
    chosen: Rendered
    rejected: Rendered
    is_think: bool = False


def render_pair_side(messages: list[dict]) -> Rendered:
    """Render one side of a preference pair, masking ONLY the final assistant turn + `<|im_end|>`."""
    if not isinstance(messages, list) or len(messages) < 2:
        raise BadConversation("too few turns")
    if any(not isinstance(m, dict) or m.get("role") not in ROLES for m in messages):
        raise BadConversation("unknown role")
    if messages[-1].get("role") != "assistant":
        raise BadConversation("final turn not assistant")
    if not (messages[-1].get("content") or "").strip():
        raise BadConversation("empty final assistant turn")

    pieces = encode([f"{m['role']}\n{m.get('content') or ''}" for m in messages])
    newline = list(_encoded("\n"))
    ids, mask, boundary = [], [], 0
    last_idx = len(messages) - 1
    for i, piece in enumerate(pieces):
        is_target = i == last_idx
        content_start = len(piece)
        if is_target:
            header = _encoded("assistant\n")
            same = 0
            while same < min(len(header), len(piece)) and piece[same] == header[same]:
                same += 1
            if same == len(header):
                content_start = same
            else:  # a token spans the header's newline and the reply's leading whitespace
                boundary += 1
                content_start = min(same + 1, len(piece))
        trained = 1 if is_target else 0
        ids += [IM_START_ID, *piece, IM_END_ID, *newline]
        mask += [0] * (1 + content_start) + [trained] * (len(piece) - content_start) + [trained] + [0] * len(newline)
    return Rendered(np.asarray(ids, dtype=np.uint16), np.asarray(mask, dtype=np.uint8), boundary)


def _normalized_prefix(messages: list[dict]) -> list[tuple[str, str]]:
    return [(m.get("role", ""), (m.get("content") or "").strip()) for m in messages[:-1]]


def render_pair(
    chosen: list[dict],
    rejected: list[dict],
    *,
    enable_thinking: bool | None = None,
    max_seq_len: int | None = 4096,
    max_think_tokens: int | None = 800,
    allow_think: bool = False,
) -> RenderedPair:
    """Validate and render a `(chosen, rejected)` pair.

    Enforces identical shared prefixes, distinct non-empty final assistant replies, clean no-think
    stripping (unless `allow_think=True`), and `max_seq_len` on both sides.
    """
    if not isinstance(chosen, list) or not isinstance(rejected, list) or len(chosen) < 2 or len(rejected) < 2:
        raise BadConversation("too few turns")
    if any(not isinstance(m, dict) or m.get("role") not in ROLES for m in (*chosen, *rejected)):
        raise BadConversation("unknown role")
    if chosen[-1].get("role") != "assistant" or rejected[-1].get("role") != "assistant":
        raise BadConversation("final turn not assistant")

    if allow_think:
        has_think = check_think_blocks(chosen, max_think_tokens) or check_think_blocks(rejected, max_think_tokens)
        is_think = has_think if enable_thinking is None else (bool(enable_thinking) or has_think)
        c_msgs = with_think_mode(chosen, is_think)
        r_msgs = with_think_mode(rejected, is_think)
    else:
        is_think = False
        c_msgs = strip_think_messages(chosen)
        r_msgs = strip_think_messages(rejected)

    if _normalized_prefix(c_msgs) != _normalized_prefix(r_msgs):
        raise BadConversation("prefix mismatch")

    c_reply = (c_msgs[-1].get("content") or "").strip()
    r_reply = (r_msgs[-1].get("content") or "").strip()
    if not c_reply or not r_reply:
        raise BadConversation("empty final assistant turn")
    if c_reply == r_reply:
        raise BadConversation("identical replies")

    c_rendered = render_pair_side(c_msgs)
    r_rendered = render_pair_side(r_msgs)
    if max_seq_len is not None and (len(c_rendered.ids) > max_seq_len or len(r_rendered.ids) > max_seq_len):
        raise BadConversation("too long")
    return RenderedPair(chosen=c_rendered, rejected=r_rendered, is_think=is_think)


def _iter_jsonl_pairs(path: Path):
    """Yield `(chosen_msgs, rejected_msgs, enable_thinking, source)` from a local JSONL file.

    Accepts either:
    - Chat-list format: `{"chosen": [{"role": ..., "content": ...}, ...], "rejected": [...]}`
    - Prompt+reply format: `{"prompt": "..." | [msgs], "chosen": "good", "rejected": "bad", "system": "..."}`
    """
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            chosen = row.get("chosen")
            rejected = row.get("rejected")
            if isinstance(chosen, str) and isinstance(rejected, str):
                prompt = row.get("prompt")
                prefix: list[dict] = []
                if row.get("system"):
                    prefix.append({"role": "system", "content": str(row["system"])})
                if isinstance(prompt, list):
                    prefix.extend(prompt)
                elif isinstance(prompt, str) and prompt.strip():
                    prefix.append({"role": "user", "content": prompt})
                else:
                    continue
                chosen = [*prefix, {"role": "assistant", "content": chosen}]
                rejected = [*prefix, {"role": "assistant", "content": rejected}]
            if not (isinstance(chosen, list) and isinstance(rejected, list)):
                continue
            mode = row.get("mode")
            enable_thinking = True if mode == "think" else (False if mode == "no_think" else None)
            source = row.get("source") or row.get("domain") or path.stem
            yield chosen, rejected, enable_thinking, source


def _make_side_writer(out_dir: Path, split: str, side: str) -> dict:
    paths = [
        out_dir / f"{split}.{side}.tokens.bin",
        out_dir / f"{split}.{side}.mask.bin",
        out_dir / f"{split}.{side}.offsets.npy",
    ]
    return {
        "paths": paths,
        "tok_f": open(paths[0], "wb"),
        "mask_f": open(paths[1], "wb"),
        "hashes": [hashlib.sha256(), hashlib.sha256()],
        "offsets": [0],
        "assistant": 0,
        "boundary": 0,
    }


def _write_rendered(side_w: dict, r: Rendered) -> None:
    for f, h, data in (
        (side_w["tok_f"], side_w["hashes"][0], r.ids.astype("<u2").tobytes()),
        (side_w["mask_f"], side_w["hashes"][1], r.mask.tobytes()),
    ):
        f.write(data)
        h.update(data)
    side_w["offsets"].append(side_w["offsets"][-1] + len(r.ids))
    side_w["assistant"] += int(r.mask.sum())
    side_w["boundary"] += r.boundary_tokens


def build_pref(
    store: Store,
    work: Path,
    *,
    fetch=fetch_smoltalk2_file,
    files: list[str] | tuple[str, ...] = SMOLTALK2_PREF_FILES,
    extra_jsonl: list[Path] | tuple[Path, ...] = (),
    max_seq_len: int = 4096,
    max_think_tokens: int = 800,
    allow_think: bool = False,
    max_pairs: int | None = None,
    test_fraction: float = 0.05,
    prefix: str = "pref",
    seed: int = 0,
    log=print,
) -> dict:
    """Build the Stage 4 preference dataset from SmolTalk2 + optional local JSONL pairs.

    Skips immediately if `<prefix>/manifest.json` already exists in the store. Extra local JSONL
    files are ingested first so custom pairs are always kept even when `max_pairs` is set.
    """
    if store.exists(f"{prefix}/manifest.json"):
        log(f"{prefix} data already prepared, skipping")
        return json.loads(store.download(f"{prefix}/manifest.json", work).read_text())

    start = time.perf_counter()
    out_dir = work / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {}
    for split in ("train", "test"):
        writers[split] = {
            "chosen": _make_side_writer(out_dir, split, "chosen"),
            "rejected": _make_side_writer(out_dir, split, "rejected"),
            "think": 0,
            "no_think": 0,
            "per_source": Counter(),
        }
    dropped = Counter()
    kept_total = 0

    def _add(chosen, rejected, enable_thinking: bool | None, source_name: str, key: str, idx: int) -> bool:
        nonlocal kept_total
        if max_pairs is not None and kept_total >= max_pairs:
            return False
        try:
            rp = render_pair(
                chosen,
                rejected,
                enable_thinking=enable_thinking,
                max_seq_len=max_seq_len,
                max_think_tokens=max_think_tokens,
                allow_think=allow_think,
            )
        except BadConversation as e:
            dropped[str(e)] += 1
            return True
        split = "test" if _is_test_row(seed, key, idx, test_fraction) else "train"
        w = writers[split]
        _write_rendered(w["chosen"], rp.chosen)
        _write_rendered(w["rejected"], rp.rejected)
        w["think" if rp.is_think else "no_think"] += 1
        w["per_source"][source_name] += 1
        kept_total += 1
        return True

    try:
        for jsonl_path in extra_jsonl:
            p = Path(jsonl_path)
            for idx, (c, r, enable_thinking, src) in enumerate(_iter_jsonl_pairs(p)):
                if not _add(c, r, enable_thinking, f"custom:{src}", p.name, idx):
                    break
            log(f"  extra {p.name}: train {len(writers['train']['chosen']['offsets']) - 1:,}, "
                f"test {len(writers['test']['chosen']['offsets']) - 1:,}")

        for filename in files:
            if max_pairs is not None and kept_total >= max_pairs:
                break
            source_path = fetch(filename, work / "download")
            idx = 0
            pf = pq.ParquetFile(source_path)
            cols = [c for c in ("chosen", "rejected", "chat_template_kwargs", "source") if c in pf.schema_arrow.names]
            stop = False
            for batch in pf.iter_batches(columns=cols):
                c_col = batch.column("chosen").to_pylist()
                r_col = batch.column("rejected").to_pylist()
                kw_col = batch.column("chat_template_kwargs").to_pylist() if "chat_template_kwargs" in cols else [None] * len(c_col)
                src_col = batch.column("source").to_pylist() if "source" in cols else [Path(filename).stem] * len(c_col)
                for c, r, kw, src in zip(c_col, r_col, kw_col, src_col):
                    think_flag = kw.get("enable_thinking") if isinstance(kw, dict) and "enable_thinking" in kw else False
                    if not _add(c, r, think_flag, src or Path(filename).stem, filename, idx):
                        stop = True
                        break
                    idx += 1
                if stop:
                    break
            source_path.unlink()
            log(f"  {filename}: train {len(writers['train']['chosen']['offsets']) - 1:,}, "
                f"test {len(writers['test']['chosen']['offsets']) - 1:,}")
    finally:
        for w in writers.values():
            for side in ("chosen", "rejected"):
                w[side]["tok_f"].close()
                w[side]["mask_f"].close()

    splits = {}
    for split, w in writers.items():
        file_entries = []
        for side in ("chosen", "rejected"):
            sw = w[side]
            with open(sw["paths"][2], "wb") as f:
                np.save(f, np.asarray(sw["offsets"], dtype=np.int64))
            for p in sw["paths"]:
                store.upload(p, f"{prefix}/{p.name}")
            side_hashes = [
                sw["hashes"][0].hexdigest(),
                sw["hashes"][1].hexdigest(),
                hashlib.sha256(sw["paths"][2].read_bytes()).hexdigest(),
            ]
            file_entries.extend({"file": f"{prefix}/{p.name}", "sha256": h} for p, h in zip(sw["paths"], side_hashes))

        c_w, r_w = w["chosen"], w["rejected"]
        n_pairs = len(c_w["offsets"]) - 1
        splits[split] = {
            "pairs": n_pairs,
            "chosen_tokens": c_w["offsets"][-1],
            "rejected_tokens": r_w["offsets"][-1],
            "chosen_assistant_tokens": c_w["assistant"],
            "rejected_assistant_tokens": r_w["assistant"],
            "boundary_tokens": c_w["boundary"] + r_w["boundary"],
            "think_pairs": w["think"],
            "no_think_pairs": w["no_think"],
            "per_source": dict(sorted(w["per_source"].items())),
            "dropped": dict(sorted(dropped.items())) if split == "train" else {},
            "files": file_entries,
        }
        log(f"{prefix} {split}: {n_pairs:,} pairs, chosen {c_w['offsets'][-1]:,} tokens "
            f"({c_w['assistant']:,} scored), rejected {r_w['offsets'][-1]:,} tokens ({r_w['assistant']:,} scored)")

    manifest = {
        "format": "fishgpt-pref-v1",
        "prefix": prefix,
        "allow_think": allow_think,
        "max_seq_len": max_seq_len,
        "max_think_tokens": max_think_tokens if allow_think else 0,
        "max_pairs": max_pairs,
        "seed": seed,
        "tokenizer": tokenizer_info(),
        "source": {
            "repo": SMOLTALK2_REPO,
            "revision": SMOLTALK2_REVISION,
            "files": list(files),
            "extra_jsonl": [Path(p).name for p in extra_jsonl],
        },
        "splits": splits,
    }
    local = out_dir / "manifest.json"
    local.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    store.upload(local, f"{prefix}/manifest.json")
    append_run_log(store, work, f"{prefix}/run_log.json", {
        "command": "pref",
        "seconds": round(time.perf_counter() - start, 1),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    return manifest
