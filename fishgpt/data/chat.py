"""Chat data: smol-smoltalk conversations in the chat format SmolLM's tokenizer was built for.

    <|im_start|>system\n{content}<|im_end|>\n      (only when the conversation has one)
    <|im_start|>user\n{content}<|im_end|>\n
    <|im_start|>assistant\n{content}<|im_end|>\n

No default system prompt is added (SmolLM2's own template would make the model call itself
SmolLM). Every token gets a mask value: 1 on the assistant's replies and their closing
<|im_end|>, which is what the chat stage trains on; 0 everywhere else.

Stored per split ("train", "test"):
    chat/<split>.tokens.bin   uint16
    chat/<split>.mask.bin     uint8, one per token
    chat/<split>.offsets.npy  int64, conversation i is tokens[offsets[i]:offsets[i+1]]
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .hub import Store, append_run_log
from .pretrain import SMOLTALK2_REPO, SMOLTALK2_REVISION, _spread_indices
from .tokenizer import IM_END_ID, IM_START_ID, encode, tokenizer_info

CHAT_REPO = "HuggingFaceTB/smol-smoltalk"
CHAT_REVISION = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
CHAT_FILES = {
    "train": [f"data/train-0000{i}-of-00004.parquet" for i in range(4)],
    "test": ["data/test-00000-of-00001.parquet"],
}
ROLES = ("system", "user", "assistant")
THINK_TAG = "/think"
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# Curated English-focused `no_think` subsets from HuggingFaceTB/smoltalk2 (SFT split).
# Pure direct answers (inline step-by-step where helpful; zero R1 `<think>` backtracking dumps)
# so 100% of our ~465M / 227M-active capacity stays focused on one clean conversational style.
SMOLTALK2_SFT_FILES: list[tuple[str, bool]] = [
    ("SFT/smoltalk_smollm3_everyday_conversations_no_think-00000-of-00001.parquet", False),
    *[(f"SFT/smoltalk_smollm3_smol_magpie_ultra_no_think-{i:05d}-of-00006.parquet", False) for i in range(6)],
    ("SFT/smoltalk_smollm3_explore_instruct_rewriting_no_think-00000-of-00001.parquet", False),
    ("SFT/smoltalk_smollm3_smol_rewrite_no_think-00000-of-00001.parquet", False),
    ("SFT/smoltalk_smollm3_smol_summarize_no_think-00000-of-00001.parquet", False),
    ("SFT/smoltalk_smollm3_systemchats_30k_no_think-00000-of-00001.parquet", False),
    ("SFT/tulu_3_sft_personas_instruction_following_no_think-00000-of-00001.parquet", False),
    *[(f"SFT/OpenHermes_2.5_no_think-{i:05d}-of-00002.parquet", False) for i in range(2)],
    ("SFT/Mixture_of_Thoughts_science_no_think-00000-of-00001.parquet", False),
    ("SFT/table_gpt_no_think-00000-of-00001.parquet", False),
    *[(f"SFT/OpenThoughts3_1.2M_no_think_no_think-{i:05d}-of-00003.parquet", False) for i in range(3)],
]


class BadConversation(ValueError):
    """The message is the reason, used to count drops."""


@dataclass
class Rendered:
    ids: np.ndarray  # uint16
    mask: np.ndarray  # uint8, 1 = trained on
    boundary_tokens: int  # tokens that span a reply's header and its first characters


@lru_cache(maxsize=None)
def _encoded(text: str) -> tuple[int, ...]:
    return tuple(encode([text])[0])


def render(messages: list[dict]) -> Rendered:
    if any(m["role"] not in ROLES for m in messages):
        raise BadConversation("unknown role")
    if not any(m["role"] == "assistant" for m in messages):
        raise BadConversation("no assistant turn")
    if any(m["role"] == "assistant" and not (m["content"] or "").strip() for m in messages):
        raise BadConversation("empty assistant turn")

    pieces = encode([f"{m['role']}\n{m['content'] or ''}" for m in messages])  # one call per conversation
    newline = list(_encoded("\n"))
    ids, mask, boundary = [], [], 0
    for m, piece in zip(messages, pieces):
        content_start = len(piece)  # i.e. nothing masked, unless this is an assistant reply
        if m["role"] == "assistant":
            header = _encoded(f"{m['role']}\n")
            same = 0
            while same < min(len(header), len(piece)) and piece[same] == header[same]:
                same += 1
            if same == len(header):
                content_start = same
            else:  # a token spans the header's newline and the reply's leading whitespace
                boundary += 1
                content_start = same + 1
        trained = 1 if m["role"] == "assistant" else 0
        ids += [IM_START_ID, *piece, IM_END_ID, *newline]
        mask += [0] * (1 + content_start) + [trained] * (len(piece) - content_start) + [trained] + [0] * len(newline)
    return Rendered(np.asarray(ids, dtype=np.uint16), np.asarray(mask, dtype=np.uint8), boundary)


def fetch_chat_file(filename: str, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(CHAT_REPO, filename, repo_type="dataset", revision=CHAT_REVISION, local_dir=str(dest)))


def _build_split(split: str, filenames: list[str], work: Path, fetch, log) -> tuple[dict, list[Path]]:
    out_dir = work / "chat"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{split}.tokens.bin", out_dir / f"{split}.mask.bin", out_dir / f"{split}.offsets.npy"]
    hashes = [hashlib.sha256(), hashlib.sha256()]
    offsets, dropped, boundary, assistant = [0], Counter(), 0, 0
    with open(paths[0], "wb") as tok_file, open(paths[1], "wb") as mask_file:
        for filename in filenames:
            source = fetch(filename, work / "download")
            for batch in pq.ParquetFile(source).iter_batches(columns=["messages"]):
                for messages in batch.column("messages").to_pylist():
                    try:
                        r = render(messages)
                    except BadConversation as e:
                        dropped[str(e)] += 1
                        continue
                    for f, h, data in ((tok_file, hashes[0], r.ids.astype("<u2").tobytes()),
                                       (mask_file, hashes[1], r.mask.tobytes())):
                        f.write(data)
                        h.update(data)
                    offsets.append(offsets[-1] + len(r.ids))
                    boundary += r.boundary_tokens
                    assistant += int(r.mask.sum())
            source.unlink()
            log(f"  {split}: {filename} done, {len(offsets) - 1:,} conversations so far")
    with open(paths[2], "wb") as f:
        np.save(f, np.asarray(offsets, dtype=np.int64))
    files = [{"file": f"chat/{p.name}", "sha256": h} for p, h in
             zip(paths, [hashes[0].hexdigest(), hashes[1].hexdigest(), hashlib.sha256(paths[2].read_bytes()).hexdigest()])]
    stats = {"conversations": len(offsets) - 1, "tokens": offsets[-1], "assistant_tokens": assistant,
             "boundary_tokens": boundary, "dropped": dict(sorted(dropped.items())), "files": files}
    return stats, paths


def build_chat(store: Store, work: Path, fetch=fetch_chat_file, files=CHAT_FILES, log=print) -> dict:
    """Render every conversation, write the three files per split, upload them, manifest last.

    Does nothing if the manifest is already in the store. Otherwise it rebuilds everything,
    which takes minutes.
    """
    if store.exists("chat/manifest.json"):
        log("chat data already prepared, skipping")
        return json.loads(store.download("chat/manifest.json", work).read_text())
    start = time.perf_counter()
    splits = {}
    for split, filenames in files.items():
        splits[split], paths = _build_split(split, filenames, work, fetch, log)
        for p in paths:
            store.upload(p, f"chat/{p.name}")
        s = splits[split]
        log(f"{split}: {s['conversations']:,} conversations, {s['tokens']:,} tokens "
            f"({s['assistant_tokens']:,} trained on), dropped {s['dropped']}, {s['boundary_tokens']:,} boundary tokens")
    manifest = {
        "format": "fishgpt-chat-v1",
        "tokenizer": tokenizer_info(),
        "source": {"repo": CHAT_REPO, "revision": CHAT_REVISION, "files": files},
        "splits": splits,
    }
    local = work / "chat" / "manifest.json"
    local.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    store.upload(local, "chat/manifest.json")
    append_run_log(store, work, "chat/run_log.json", {
        "command": "chat", "seconds": round(time.perf_counter() - start, 1),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    return manifest


# ---- v2 dual-mode SFT (SmolTalk2 + Mac Studio Muse Glimmer 1.5 JSONL) -----------------------


def fetch_smoltalk2_file(filename: str, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        SMOLTALK2_REPO, filename, repo_type="dataset", revision=SMOLTALK2_REVISION, local_dir=str(dest)
    ))


def with_think_mode(messages: list[dict], enable_thinking: bool) -> list[dict]:
    """Attach a consistent `/think` marker to the system message when thinking mode is enabled."""
    if not enable_thinking:
        return messages
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        content = out[0].get("content") or ""
        if THINK_TAG not in content.splitlines():
            out[0]["content"] = f"{content}\n{THINK_TAG}" if content.strip() else THINK_TAG
        return out
    return [{"role": "system", "content": THINK_TAG}, *out]


def check_think_blocks(messages: list[dict], max_think_tokens: int | None) -> bool:
    """Validate `<think>...</think>` balance and token budget across assistant turns.
    Returns True if any assistant turn contains a `<think>` block."""
    has_think = False
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content") or ""
        opens, closes = content.count("<think>"), content.count("</think>")
        if opens != closes:
            raise BadConversation("malformed think tags")
        if opens:
            has_think = True
            matches = list(_THINK_RE.finditer(content))
            if len(matches) != opens:
                raise BadConversation("malformed think tags")
            if max_think_tokens is not None:
                for match in matches:
                    if len(encode([match.group(1)])[0]) > max_think_tokens:
                        raise BadConversation("think too long")
    return has_think


def strip_think_messages(messages: list[dict]) -> list[dict]:
    """Remove any `<think>...</think>` blocks from assistant turns (raising BadConversation on
    unclosed/malformed tags) so pure no-think SFT never trains on `<think>` tags."""
    out = []
    for m in messages:
        d = dict(m)
        if d.get("role") == "assistant":
            content = d.get("content") or ""
            opens, closes = content.count("<think>"), content.count("</think>")
            if opens != closes:
                raise BadConversation("malformed think tags")
            if opens:
                matches = list(_THINK_RE.finditer(content))
                if len(matches) != opens:
                    raise BadConversation("malformed think tags")
                d["content"] = _THINK_RE.sub("", content).strip()
        out.append(d)
    return out


def render_clean(messages: list[dict], *, max_seq_len: int | None = 4096) -> Rendered:
    """Pure no-think rendering: strips any stray `<think>` blocks, validates, and enforces max_seq_len."""
    rendered = render(strip_think_messages(messages))
    if max_seq_len is not None and len(rendered.ids) > max_seq_len:
        raise BadConversation("too long")
    return rendered


def render_dual(
    messages: list[dict],
    *,
    enable_thinking: bool | None = None,
    max_seq_len: int | None = 4096,
    max_think_tokens: int | None = 800,
) -> tuple[Rendered, bool]:
    """Validate, apply dual-mode `/think` convention, render, and enforce `max_seq_len`."""
    has_think = check_think_blocks(messages, max_think_tokens)
    is_think = has_think if enable_thinking is None else (bool(enable_thinking) or has_think)
    rendered = render(with_think_mode(messages, is_think))
    if max_seq_len is not None and len(rendered.ids) > max_seq_len:
        raise BadConversation("too long")
    return rendered, is_think


def _is_test_row(seed: int, key: str, idx: int, test_fraction: float) -> bool:
    digest = hashlib.blake2b(f"{seed}:{key}:{idx}".encode(), digest_size=8).digest()
    val = int.from_bytes(digest, "little") / (1 << 64)
    return val < test_fraction


def _iter_jsonl_conversations(path: Path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = row.get("messages")
            if not isinstance(msgs, list):
                continue
            mode = row.get("mode")
            enable_thinking = True if mode == "think" else (False if mode == "no_think" else None)
            source = row.get("source") or row.get("domain") or path.stem
            yield msgs, enable_thinking, source


def build_chat_v2(
    store: Store,
    work: Path,
    *,
    fetch=fetch_smoltalk2_file,
    files: list[tuple[str, bool]] = SMOLTALK2_SFT_FILES,
    extra_jsonl: list[Path] | tuple[Path, ...] = (),
    max_seq_len: int = 4096,
    max_think_tokens: int = 800,
    allow_think: bool = False,
    test_fraction: float = 0.05,
    prefix: str = "chat_v2",
    seed: int = 0,
    log=print,
) -> dict:
    """Build the v2 SFT dataset from curated SmolTalk2 + optional local Muse Glimmer 1.5 JSONL.
    Defaults to pure `no_think` (`allow_think=False`): strips any `<think>` tags and keeps clean
    direct answers (including inline step-by-step math/code). Set `allow_think=True` to keep
    `/think` dual-mode traces capped at `max_think_tokens`."""
    if store.exists(f"{prefix}/manifest.json"):
        log(f"{prefix} data already prepared, skipping")
        return json.loads(store.download(f"{prefix}/manifest.json", work).read_text())

    start = time.perf_counter()
    out_dir = work / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {}
    for split in ("train", "test"):
        paths = [out_dir / f"{split}.tokens.bin", out_dir / f"{split}.mask.bin", out_dir / f"{split}.offsets.npy"]
        writers[split] = {
            "paths": paths,
            "tok_f": open(paths[0], "wb"),
            "mask_f": open(paths[1], "wb"),
            "hashes": [hashlib.sha256(), hashlib.sha256()],
            "offsets": [0],
            "assistant": 0,
            "boundary": 0,
            "think": 0,
            "no_think": 0,
            "per_source": Counter(),
        }
    dropped = Counter()

    def _add(msgs, enable_thinking: bool | None, source_name: str, key: str, idx: int) -> None:
        try:
            if allow_think:
                r, is_think = render_dual(
                    msgs, enable_thinking=enable_thinking, max_seq_len=max_seq_len, max_think_tokens=max_think_tokens
                )
            else:
                r, is_think = render_clean(msgs, max_seq_len=max_seq_len), False
        except BadConversation as e:
            dropped[str(e)] += 1
            return
        split = "test" if _is_test_row(seed, key, idx, test_fraction) else "train"
        w = writers[split]
        for f, h, data in ((w["tok_f"], w["hashes"][0], r.ids.astype("<u2").tobytes()),
                           (w["mask_f"], w["hashes"][1], r.mask.tobytes())):
            f.write(data)
            h.update(data)
        w["offsets"].append(w["offsets"][-1] + len(r.ids))
        w["assistant"] += int(r.mask.sum())
        w["boundary"] += r.boundary_tokens
        w["think" if is_think else "no_think"] += 1
        w["per_source"][source_name] += 1

    try:
        for filename, default_think in files:
            source_path = fetch(filename, work / "download")
            idx = 0
            pf = pq.ParquetFile(source_path)
            cols = [c for c in ("messages", "chat_template_kwargs", "source") if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(columns=cols):
                msgs_col = batch.column("messages").to_pylist()
                kwargs_col = batch.column("chat_template_kwargs").to_pylist() if "chat_template_kwargs" in cols else [None] * len(msgs_col)
                src_col = batch.column("source").to_pylist() if "source" in cols else [Path(filename).stem] * len(msgs_col)
                for msgs, kw, src in zip(msgs_col, kwargs_col, src_col):
                    think_flag = kw.get("enable_thinking") if isinstance(kw, dict) and "enable_thinking" in kw else default_think
                    _add(msgs, think_flag, src or Path(filename).stem, filename, idx)
                    idx += 1
            source_path.unlink()
            log(f"  {filename}: train {len(writers['train']['offsets']) - 1:,}, test {len(writers['test']['offsets']) - 1:,}")

        for jsonl_path in extra_jsonl:
            p = Path(jsonl_path)
            for idx, (msgs, enable_thinking, src) in enumerate(_iter_jsonl_conversations(p)):
                _add(msgs, enable_thinking, f"distill:{src}", p.name, idx)
            log(f"  extra {p.name}: train {len(writers['train']['offsets']) - 1:,}, test {len(writers['test']['offsets']) - 1:,}")
    finally:
        for w in writers.values():
            w["tok_f"].close()
            w["mask_f"].close()

    splits = {}
    for split, w in writers.items():
        with open(w["paths"][2], "wb") as f:
            np.save(f, np.asarray(w["offsets"], dtype=np.int64))
        for p in w["paths"]:
            store.upload(p, f"{prefix}/{p.name}")
        file_entries = [
            {"file": f"{prefix}/{p.name}", "sha256": h}
            for p, h in zip(w["paths"], [w["hashes"][0].hexdigest(), w["hashes"][1].hexdigest(),
                                         hashlib.sha256(w["paths"][2].read_bytes()).hexdigest()])
        ]
        splits[split] = {
            "conversations": len(w["offsets"]) - 1,
            "tokens": w["offsets"][-1],
            "assistant_tokens": w["assistant"],
            "boundary_tokens": w["boundary"],
            "think_conversations": w["think"],
            "no_think_conversations": w["no_think"],
            "per_source": dict(sorted(w["per_source"].items())),
            "dropped": dict(sorted(dropped.items())) if split == "train" else {},
            "files": file_entries,
        }
        log(f"{prefix} {split}: {splits[split]['conversations']:,} conversations "
            f"({w['think']:,} think / {w['no_think']:,} no_think), {w['offsets'][-1]:,} tokens "
            f"({w['assistant']:,} trained on)")

    manifest = {
        "format": "fishgpt-chat-v2",
        "prefix": prefix,
        "allow_think": allow_think,
        "max_seq_len": max_seq_len,
        "max_think_tokens": max_think_tokens if allow_think else 0,
        "seed": seed,
        "tokenizer": tokenizer_info(),
        "source": {
            "repo": SMOLTALK2_REPO,
            "revision": SMOLTALK2_REVISION,
            "files": [f for f, _ in files],
            "extra_jsonl": [Path(p).name for p in extra_jsonl],
        },
        "splits": splits,
    }
    local = out_dir / "manifest.json"
    local.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    store.upload(local, f"{prefix}/manifest.json")
    append_run_log(store, work, f"{prefix}/run_log.json", {
        "command": "chat-v2", "seconds": round(time.perf_counter() - start, 1),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    return manifest
