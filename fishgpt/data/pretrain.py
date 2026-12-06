"""Pretraining data: FineWeb-Edu and Cosmopedia, tokenized, shuffled and cut into shards.

Stage 1 turns each corpus file into two files, uploaded to the dataset repo as soon as they're
done, so a disconnect loses at most one file's work:

    tokenized/<source>/<stem>.tokens.bin    uint16, every document followed by <|endoftext|>
    tokenized/<source>/<stem>.offsets.npy   int64, document i is tokens[offsets[i]:offsets[i+1]]

Stage 2 (below) shuffles all documents together and writes the training and validation shards.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .hub import Store, append_run_log
from .tokenizer import EOS_ID, encode, tokenizer_info

SEED, VAL_TOKENS, SHARD_TOKENS = 0, 10_000_000, 100_000_000

CORPUS_REPO = "HuggingFaceTB/smollm-corpus"
CORPUS_REVISION = "3ba9d605774198c5868892d7a8deda78031a781f"

# Spread evenly across each list: FineWeb-Edu's files are sorted by crawl date, so this covers
# many years instead of only the earliest.
PRETRAIN_INPUTS: list[tuple[str, str]] = [
    *[("fineweb-edu-dedup", f"train-{i:05d}-of-00234.parquet") for i in (29, 88, 146, 205)],
    *[("cosmopedia-v2", f"train-{i:05d}-of-00104.parquet") for i in (13, 39, 65, 91)],
]


def fetch_corpus_file(source: str, filename: str, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        CORPUS_REPO, f"{source}/{filename}", repo_type="dataset", revision=CORPUS_REVISION, local_dir=str(dest)
    )
    return Path(path)


def tokenize_parquet(parquet: Path, out_dir: Path, name: str) -> tuple[Path, Path, dict]:
    """Tokenize the `text` column of one parquet file, one row group at a time.

    Empty or missing documents are skipped and counted. The outputs are written under temporary
    names and renamed only when complete.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens_path, offsets_path = out_dir / f"{name}.tokens.bin", out_dir / f"{name}.offsets.npy"
    tmp_tokens, tmp_offsets = tokens_path.with_suffix(".bin.tmp"), offsets_path.with_suffix(".npy.tmp")
    offsets, total, skipped = [0], 0, 0
    parquet_file = pq.ParquetFile(parquet)
    with open(tmp_tokens, "wb") as out:
        for group in range(parquet_file.num_row_groups):
            texts = parquet_file.read_row_group(group, columns=["text"]).column("text").to_pylist()
            kept = [t for t in texts if t]
            skipped += len(texts) - len(kept)
            if not kept:
                continue
            encoded = encode(kept)
            lengths = np.fromiter((len(ids) + 1 for ids in encoded), dtype=np.int64, count=len(encoded))
            chunk = np.full(int(lengths.sum()), EOS_ID, dtype="<u2")
            ends = np.cumsum(lengths)
            for ids, end, length in zip(encoded, ends, lengths):
                chunk[end - length : end - 1] = ids
            out.write(chunk.tobytes())
            offsets.extend((total + ends).tolist())
            total += int(ends[-1])
    with open(tmp_offsets, "wb") as f:
        np.save(f, np.asarray(offsets, dtype=np.int64))
    tmp_tokens.replace(tokens_path)
    tmp_offsets.replace(offsets_path)
    return tokens_path, offsets_path, {"documents": len(offsets) - 1, "tokens": total, "skipped_empty": skipped}


def stage1(store: Store, work: Path, inputs=PRETRAIN_INPUTS, fetch=fetch_corpus_file, log=print) -> list[dict]:
    """Tokenize every input not yet in the store. Returns what this run did, for the run log."""
    done = []
    for source, filename in inputs:
        stem = filename.removesuffix(".parquet")
        remote = f"tokenized/{source}/{stem}"
        if store.exists(f"{remote}.offsets.npy"):  # uploaded last, so its presence means done
            log(f"{source}/{filename}: already tokenized, skipping")
            continue
        start = time.perf_counter()
        out_dir = work / "tokenized" / source
        tokens, offsets = out_dir / f"{stem}.tokens.bin", out_dir / f"{stem}.offsets.npy"
        if tokens.is_file() and offsets.is_file():  # finished on this disk before an upload failed
            log(f"{source}/{filename}: already tokenized on this disk, uploading")
            ends = np.load(offsets)
            stats = {"documents": len(ends) - 1, "tokens": int(ends[-1]), "skipped_empty": None}
        else:
            log(f"{source}/{filename}: downloading")
            parquet = fetch(source, filename, work / "download")
            log(f"{source}/{filename}: tokenizing")
            tokens, offsets, stats = tokenize_parquet(parquet, out_dir, stem)
            parquet.unlink()
        store.upload(tokens, f"{remote}.tokens.bin")
        store.upload(offsets, f"{remote}.offsets.npy")
        seconds = time.perf_counter() - start
        skipped = "" if stats["skipped_empty"] is None else f" ({stats['skipped_empty']} empty skipped)"
        log(f"{source}/{filename}: {stats['documents']:,} documents, {stats['tokens']:,} tokens"
            f"{skipped}, {seconds / 60:.1f} min")
        done.append({"input": f"{source}/{filename}", "seconds": round(seconds, 1), **stats})
    return done


# ---- stage 2: shuffle, split, shard ---------------------------------------------------------


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """A fixed integer hash (uint64 arithmetic wraps). Unlike numpy's random generators, its
    output can't change between numpy versions, so the shuffle is the same on every machine."""
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def shuffle_order(seed: int, docs_per_input: list[int]) -> np.ndarray:
    """Every (input, document) pair, in shuffled order: shape (n, 2), int64."""
    inp = np.repeat(np.arange(len(docs_per_input), dtype=np.uint64), docs_per_input)
    doc = np.concatenate([np.arange(n, dtype=np.uint64) for n in docs_per_input] or [np.zeros(0, np.uint64)])
    key = _splitmix64((np.uint64(seed) << np.uint64(48)) | (inp << np.uint64(32)) | doc)
    order = np.argsort(key, kind="stable")
    return np.stack([inp[order], doc[order]], axis=1).astype(np.int64)


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True)
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _fetch_stage1(store: Store, work: Path, source: str, stem: str) -> tuple[np.memmap, np.ndarray]:
    """The stage-1 files of one input, downloaded unless already on this disk at the right size."""
    paths = []
    for suffix in (".tokens.bin", ".offsets.npy"):
        remote = f"tokenized/{source}/{stem}{suffix}"
        local = work / remote
        if not (local.is_file() and local.stat().st_size == store.size(remote)):
            local = store.download(remote, work)
        paths.append(local)
    return np.memmap(paths[0], dtype="<u2", mode="r"), np.load(paths[1])


class _ShardWriter:
    """Writes documents back to back into shards of exactly `shard_tokens` tokens (the last one
    shorter), uploading each shard unless the store already has it at the same size."""

    def __init__(self, store, work, split, shard_tokens, sources, log):
        self.store, self.split, self.shard_tokens, self.sources, self.log = store, split, shard_tokens, sources, log
        self.dir = work / "pretrain" / split
        self.dir.mkdir(parents=True, exist_ok=True)
        self.buffer = np.empty(shard_tokens, dtype="<u2")
        self.used, self.per_source, self.shards = 0, dict.fromkeys(sources, 0), []

    def add(self, tokens: np.ndarray, source: str) -> None:
        while len(tokens):
            take = min(len(tokens), self.shard_tokens - self.used)
            self.buffer[self.used : self.used + take] = tokens[:take]
            self.used += take
            self.per_source[source] += take
            tokens = tokens[take:]
            if self.used == self.shard_tokens:
                self.flush()

    def flush(self) -> None:
        if self.used == 0:
            return
        name = f"{len(self.shards):05d}.bin"
        remote, local = f"pretrain/{self.split}/{name}", self.dir / name
        data = self.buffer[: self.used].tobytes()
        local.write_bytes(data)
        if self.store.size(remote) != len(data):
            self.store.upload(local, remote)
        local.unlink()
        self.shards.append({"file": remote, "tokens": self.used, "sha256": hashlib.sha256(data).hexdigest(),
                            "tokens_per_source": dict(self.per_source)})
        self.log(f"  {remote}: {self.used:,} tokens")
        self.used, self.per_source = 0, dict.fromkeys(self.sources, 0)


def stage2(store: Store, work: Path, inputs=PRETRAIN_INPUTS, seed=SEED, val_tokens=VAL_TOKENS,
           shard_tokens=SHARD_TOKENS, log=print) -> dict:
    """Shuffle every document of every input together, split off validation, write the shards.

    The result depends only on the stage-1 files and the seed, so a rerun after a disconnect
    rebuilds identical shards and skips the ones already uploaded. The manifest goes up last.
    """
    start = time.perf_counter()
    missing = [f"{source}/{filename}" for source, filename in inputs
               if not store.exists(f"tokenized/{source}/{filename.removesuffix('.parquet')}.offsets.npy")]
    if missing:
        raise FileNotFoundError("stage 1 (tokenize) hasn't finished these inputs: " + ", ".join(missing))

    tokens, offsets = zip(*(_fetch_stage1(store, work, s, f.removesuffix(".parquet")) for s, f in inputs))
    sources = sorted({source for source, _ in inputs})
    source_of = [source for source, _ in inputs]
    counts = [len(o) - 1 for o in offsets]
    order = shuffle_order(seed, counts)
    first_doc = np.concatenate([[0], np.cumsum(counts)])
    lengths = np.concatenate([np.diff(o) for o in offsets])[first_doc[order[:, 0]] + order[:, 1]]
    n_val = min(int(np.searchsorted(np.cumsum(lengths), val_tokens)) + 1, len(order))
    log(f"{len(order):,} documents, {int(lengths.sum()):,} tokens; validation: the first {n_val:,} documents")

    splits = {}
    for split, part in (("val", order[:n_val]), ("train", order[n_val:])):
        writer = _ShardWriter(store, work, split, shard_tokens, sources, log)
        for i, d in part:
            writer.add(tokens[i][offsets[i][d] : offsets[i][d + 1]], source_of[i])
        writer.flush()
        per_source = {s: sum(sh["tokens_per_source"][s] for sh in writer.shards) for s in sources}
        splits[split] = {"documents": len(part), "tokens": sum(per_source.values()),
                         "tokens_per_source": per_source, "shards": writer.shards}

    manifest = {
        "format": "fishgpt-pretrain-v1",
        "dtype": "uint16",
        "eos_id": EOS_ID,
        "seed": seed,
        "tokenizer": tokenizer_info(),
        "source": {"repo": CORPUS_REPO, "revision": CORPUS_REVISION, "files": [f"{s}/{f}" for s, f in inputs]},
        "git_commit": _git_commit(),
        "splits": splits,
    }
    local = work / "pretrain" / "manifest.json"
    local.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    store.upload(local, "pretrain/manifest.json")
    append_run_log(store, work, "pretrain/run_log.json", {
        "command": "mix", "seconds": round(time.perf_counter() - start, 1),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    return manifest
