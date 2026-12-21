"""Reading the prepared data, and `verify`: check every file against its manifest and show samples.

verify is meant to run from a fresh runtime, so it checks what's actually in the dataset repo,
not what happens to be left on a local disk.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .hub import Store
from .tokenizer import EOS_ID, VOCAB_SIZE, decode, tokenizer_info


class VerifyError(RuntimeError):
    pass


def read_tokens(path: Path, dtype=np.uint16) -> np.memmap:
    return np.memmap(path, dtype=np.dtype(dtype).newbyteorder("<"), mode="r")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _checked(store: Store, work: Path, remote: str, sha256: str) -> Path:
    local = store.download(remote, work)
    if _sha256(local) != sha256:
        raise VerifyError(f"{remote}: checksum doesn't match the manifest (the file is damaged or was changed)")
    return local


def _manifest(store: Store, work: Path, name: str, step: str) -> dict:
    path = f"{name}/manifest.json"
    if not store.exists(path):
        raise VerifyError(f"{path} is missing: run the {step} step first")
    m = json.loads(store.download(path, work).read_text())
    if m["tokenizer"]["sha256"] != tokenizer_info()["sha256"]:
        raise VerifyError(f"{path}: data was made with a different tokenizer than the one fishgpt loads")
    return m


def load_manifest(store: Store, work: Path, name: str) -> dict:
    """The manifest of a prepared dataset prefix ("pretrain", "anneal", "chat", "chat_v2", "pref", ...),
    checked against the tokenizer fishgpt loads."""
    step = {"pretrain": "mix", "anneal": "anneal", "chat": "chat", "chat_v2": "chat-v2", "pref": "pref"}.get(name, name)
    return _manifest(store, work, name, step)


def fetch(store: Store, work: Path, entry: dict) -> Path:
    """Download one file listed in a manifest ({"file": ..., "sha256": ...}) and check it."""
    return _checked(store, work, entry["file"], entry["sha256"])


def _verify_pretrain(store: Store, work: Path, m: dict, lines: list[str], label: str = "pretrain") -> dict[str, list[Path]]:
    local = {}
    for split in ("train", "val"):
        s, eos, local[split] = m["splits"][split], 0, []
        for shard in s["shards"]:
            path = _checked(store, work, shard["file"], shard["sha256"])
            tokens = read_tokens(path)
            if len(tokens) != shard["tokens"]:
                raise VerifyError(f"{shard['file']}: {len(tokens):,} tokens, the manifest says {shard['tokens']:,}")
            if len(tokens) and int(tokens.max()) >= VOCAB_SIZE:
                raise VerifyError(f"{shard['file']}: contains token IDs outside the {VOCAB_SIZE:,}-entry vocabulary")
            eos += int(np.count_nonzero(tokens == EOS_ID))
            local[split].append(path)
        if eos != s["documents"]:
            raise VerifyError(f"{label} {split}: {eos:,} <|endoftext|> tokens but {s['documents']:,} documents")
        per_source = ", ".join(f"{k} {v:,}" for k, v in s["tokens_per_source"].items())
        lines.append(f"{label} {split}: {s['documents']:,} documents, {s['tokens']:,} tokens in "
                     f"{len(s['shards'])} shards ({per_source})")
    full = [sh for sh in m["splits"]["train"]["shards"] if sh["tokens"] == m["splits"]["train"]["shards"][0]["tokens"]]
    for source in m["splits"]["train"]["tokens_per_source"]:
        shares = [sh["tokens_per_source"][source] / sh["tokens"] for sh in full]
        lines.append(f"  share of {source} across the full training shards: {min(shares):.1%} to {max(shares):.1%}")
    return local


def _verify_chat(store: Store, work: Path, m: dict, lines: list[str], label: str = "chat") -> dict[str, tuple]:
    local = {}
    for split, s in m["splits"].items():
        paths = {Path(f["file"]).name: _checked(store, work, f["file"], f["sha256"]) for f in s["files"]}
        tokens = read_tokens(paths[f"{split}.tokens.bin"])
        mask = read_tokens(paths[f"{split}.mask.bin"], np.uint8)
        offsets = np.load(paths[f"{split}.offsets.npy"])
        if not (len(tokens) == len(mask) == offsets[-1] == s["tokens"]) or len(offsets) != s["conversations"] + 1:
            raise VerifyError(f"{label} {split}: tokens, mask and offsets don't line up with each other or the manifest")
        if len(tokens) and int(tokens.max()) >= VOCAB_SIZE:
            raise VerifyError(f"{label}/{split}.tokens.bin: contains token IDs outside the vocabulary")
        if int(mask.sum(dtype=np.int64)) != s["assistant_tokens"]:
            raise VerifyError(f"{label}/{split}.mask.bin: marks {int(mask.sum()):,} tokens, the manifest says {s['assistant_tokens']:,}")
        lines.append(f"{label} {split}: {s['conversations']:,} conversations, {s['tokens']:,} tokens "
                     f"({s['assistant_tokens']:,} trained on), dropped {s['dropped'] or 'none'}, "
                     f"{s['boundary_tokens']:,} boundary tokens")
        local[split] = (tokens, mask, offsets)
    return local


def _verify_pref(store: Store, work: Path, m: dict, lines: list[str], label: str = "pref") -> dict[str, tuple]:
    local = {}
    for split, s in m["splits"].items():
        paths = {Path(f["file"]).name: _checked(store, work, f["file"], f["sha256"]) for f in s["files"]}
        sides = {}
        for side in ("chosen", "rejected"):
            tokens = read_tokens(paths[f"{split}.{side}.tokens.bin"])
            mask = read_tokens(paths[f"{split}.{side}.mask.bin"], np.uint8)
            offsets = np.load(paths[f"{split}.{side}.offsets.npy"])
            if not (len(tokens) == len(mask) == offsets[-1] == s[f"{side}_tokens"]) or len(offsets) != s["pairs"] + 1:
                raise VerifyError(
                    f"{label} {split} ({side}): tokens, mask and offsets don't line up with each other or the manifest"
                )
            if len(tokens) and int(tokens.max()) >= VOCAB_SIZE:
                raise VerifyError(f"{label}/{split}.{side}.tokens.bin: contains token IDs outside the vocabulary")
            if int(mask.sum(dtype=np.int64)) != s[f"{side}_assistant_tokens"]:
                raise VerifyError(
                    f"{label}/{split}.{side}.mask.bin: marks {int(mask.sum()):,} tokens, "
                    f"the manifest says {s[f'{side}_assistant_tokens']:,}"
                )
            sides[side] = (tokens, mask, offsets)
        lines.append(
            f"{label} {split}: {s['pairs']:,} pairs, chosen {s['chosen_tokens']:,} tokens "
            f"({s['chosen_assistant_tokens']:,} scored), rejected {s['rejected_tokens']:,} tokens "
            f"({s['rejected_assistant_tokens']:,} scored), dropped {s['dropped'] or 'none'}"
        )
        local[split] = (*sides["chosen"], *sides["rejected"])
    return local


def _show_conversation(tokens, mask) -> str:
    """Decode a conversation with the trained-on parts wrapped in [[ ]]."""
    edges = np.flatnonzero(np.diff(mask.astype(np.int8))) + 1
    out = []
    for run_tokens, run_mask in zip(np.split(np.asarray(tokens), edges), np.split(np.asarray(mask), edges)):
        text = decode(run_tokens.tolist())
        out.append(f"[[{text}]]" if run_mask[0] else text)
    return "".join(out)


def verify(
    store: Store,
    work: Path,
    samples: int = 3,
    pretrain_prefix: str | None = "pretrain",
    chat_prefix: str | None = "chat",
    pref_prefix: str | None = None,
) -> str:
    """Check every file against its manifest; return a report. Raises VerifyError on any problem."""
    work = Path(work)
    lines: list[str] = []
    shards = None
    if pretrain_prefix is not None:
        pretrain = load_manifest(store, work, pretrain_prefix)
        shards = _verify_pretrain(store, work, pretrain, lines, label=pretrain_prefix)
    conversations = None
    if chat_prefix is not None:
        chat = load_manifest(store, work, chat_prefix)
        conversations = _verify_chat(store, work, chat, lines, label=chat_prefix)
    preferences = None
    if pref_prefix is not None:
        pref = load_manifest(store, work, pref_prefix)
        preferences = _verify_pref(store, work, pref, lines, label=pref_prefix)
    lines.insert(0, "all checksums match; token counts, document counts and the chat mask agree with the manifests")

    rng = np.random.default_rng(0)
    if shards is not None:
        for split in ("train", "val"):
            for _ in range(samples):
                tokens = read_tokens(shards[split][rng.integers(len(shards[split]))])
                start = int(rng.integers(max(1, len(tokens) - 200)))
                lines += [f"\n--- a random 200-token window from {pretrain_prefix} {split} ---",
                          decode(tokens[start : start + 200].tolist())]
    if conversations is not None:
        tokens, mask, offsets = conversations["train"]
        for _ in range(samples):
            i = int(rng.integers(len(offsets) - 1))
            a, b = offsets[i], offsets[i + 1]
            lines += [f"\n--- {chat_prefix} train conversation {i:,} ([[ ]] = what the model is trained to write) ---",
                      _show_conversation(tokens[a:b], mask[a:b])]
    if preferences is not None:
        c_tok, c_mask, c_off, r_tok, r_mask, r_off = preferences["train"]
        if len(c_off) > 1:
            for _ in range(min(samples, len(c_off) - 1)):
                i = int(rng.integers(len(c_off) - 1))
                ca, cb = c_off[i], c_off[i + 1]
                ra, rb = r_off[i], r_off[i + 1]
                lines += [
                    f"\n--- {pref_prefix} train pair {i:,} CHOSEN ([[ ]] = scored response) ---",
                    _show_conversation(c_tok[ca:cb], c_mask[ca:cb]),
                    f"--- {pref_prefix} train pair {i:,} REJECTED ([[ ]] = scored response) ---",
                    _show_conversation(r_tok[ra:rb], r_mask[ra:rb]),
                ]
    return "\n".join(lines)
