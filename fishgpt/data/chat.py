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
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .hub import Store, append_run_log
from .tokenizer import IM_END_ID, IM_START_ID, encode, tokenizer_info

CHAT_REPO = "HuggingFaceTB/smol-smoltalk"
CHAT_REVISION = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
CHAT_FILES = {
    "train": [f"data/train-0000{i}-of-00004.parquet" for i in range(4)],
    "test": ["data/test-00000-of-00001.parquet"],
}
ROLES = ("system", "user", "assistant")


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
