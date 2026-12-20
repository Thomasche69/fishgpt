"""Pretraining and WSD annealing data: tokenized, shuffled and cut into 100M-token shards.

v1 (fish_s, 4.44B tokens): 4 fineweb-edu-dedup + 4 cosmopedia-v2 files from smollm-corpus
(kept as PRETRAIN_INPUTS / V1_PRETRAIN_INPUTS for full historical reproducibility).

v2 (Fish-1000 on G4): multi-source ungated direct-text Parquet corpora split into two strictly
disjoint sets (pure no-think; inline step-by-step solutions without `<think>` backtracking):
    pretrain/   ~16B base tokens (FineWeb-Edu + Cosmopedia-v2 + FineMath-4plus + OPC code)
    anneal/     ~4B WSD decay tokens (Cosmopedia-v2 + FineMath-4plus + OPC code + SmolTalk2 no_think + optional Glimmer knowledge JSONL)

Stage 1 turns each input parquet file into:
    tokenized/<source>/<stem>.tokens.bin    uint16, every document followed by <|endoftext|>
    tokenized/<source>/<stem>.offsets.npy   int64, document i is tokens[offsets[i]:offsets[i+1]]

With `upload=False` (`--local-mix`), Stage 1 keeps tokenized intermediates on local disk so Stage 2
uploads only the finished 100M-token shards — avoiding the 2x Hugging Face storage peak.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .hub import Store, append_run_log
from .tokenizer import EOS_ID, IM_END_ID, IM_START_ID, encode, tokenizer_info

SEED, VAL_TOKENS, SHARD_TOKENS = 0, 10_000_000, 100_000_000

CORPUS_REPO = "HuggingFaceTB/smollm-corpus"
CORPUS_REVISION = "3ba9d605774198c5868892d7a8deda78031a781f"

FINEMATH_REPO = "HuggingFaceTB/finemath"
FINEMATH_REVISION = "e92b25a616738fe95dc186b64dfb19f9c8525594"

OPC_CODE_REPO = "OpenCoder-LLM/opc-fineweb-code-corpus"
OPC_CODE_REVISION = "9e8e48e666c226294d6f9e6c2e13f2c84c1c06f3"

SMOLTALK2_REPO = "HuggingFaceTB/smoltalk2"
SMOLTALK2_REVISION = "fc6cc2103c066455aade5d7fbb346039ae36ca5e"

# v1 (fish_s, 2026-12-10): 4.44B tokens, 75.6% FineWeb-Edu + 24.4% Cosmopedia-v2.
# Spread evenly across each list: FineWeb-Edu's files are sorted by crawl date, so this covers
# many years instead of only the earliest.
PRETRAIN_INPUTS: list[tuple[str, str]] = [
    *[("fineweb-edu-dedup", f"train-{i:05d}-of-00234.parquet") for i in (29, 88, 146, 205)],
    *[("cosmopedia-v2", f"train-{i:05d}-of-00104.parquet") for i in (13, 39, 65, 91)],
]
V1_PRETRAIN_INPUTS = PRETRAIN_INPUTS

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass(frozen=True)
class SourceFile:
    """One pinned Parquet file from a Hugging Face dataset repo."""

    source: str  # logical mix bucket, e.g. "fineweb-edu-dedup", "finemath-4plus", "opc-code"
    repo: str
    revision: str
    path: str  # path inside the HF repo
    kind: str = "text"  # "text" (reads `text` column) or "messages" (renders chat turns)
    max_tokens: int | None = None  # optional document token cap (used for concise reasoning traces)
    max_think_tokens: int | None = None  # optional cap on <think>...</think> tokens

    @property
    def stem(self) -> str:
        return Path(self.path).name.removesuffix(".parquet")

    @property
    def label(self) -> str:
        return f"{self.source}/{Path(self.path).name}"


def _as_source_file(item: tuple[str, str] | SourceFile) -> SourceFile:
    if isinstance(item, SourceFile):
        return item
    source, filename = item
    return SourceFile(source=source, repo=CORPUS_REPO, revision=CORPUS_REVISION, path=f"{source}/{filename}")


def _spread_indices(total: int, count: int, exclude: set[int] = frozenset()) -> list[int]:
    """`count` evenly spread indices in [0, total), skipping any index in `exclude`."""
    pool = [i for i in range(total) if i not in exclude]
    if count <= 0:
        return []
    if count >= len(pool):
        return pool
    step = len(pool) / count
    return [pool[int((k + 0.5) * step)] for k in range(count)]


def v2_base_inputs(scale: float = 1.0) -> list[SourceFile]:
    """v2 Stage 1 Base pretraining mix (~16B tokens at scale=1.0):
    ~46% fineweb-edu-dedup, ~24% cosmopedia-v2, ~15% finemath-4plus, ~15% opc-fineweb-code-corpus.
    `scale` scales file counts proportionally (e.g. 1.25 -> ~20B tokens, 0.75 -> ~12B tokens).
    Indices are disjoint from v2_anneal_inputs() for scale <= 2.0.
    """
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    n_edu = max(1, round(9 * scale))
    n_cosmo = max(1, round(14 * scale))
    n_math = max(1, round(16 * scale))
    n_code = max(1, round(18 * scale))

    # Reserve odd/offset indices for annealing so Stage 1 and Stage 2 never share a file.
    anneal_cosmo = set(_spread_indices(104, 10))
    anneal_math = set(_spread_indices(64, 12))
    anneal_code = set(_spread_indices(510, 12))

    return [
        *[SourceFile("fineweb-edu-dedup", CORPUS_REPO, CORPUS_REVISION,
                     f"fineweb-edu-dedup/train-{i:05d}-of-00234.parquet")
          for i in _spread_indices(234, n_edu)],
        *[SourceFile("cosmopedia-v2", CORPUS_REPO, CORPUS_REVISION,
                     f"cosmopedia-v2/train-{i:05d}-of-00104.parquet")
          for i in _spread_indices(104, n_cosmo, exclude=anneal_cosmo)],
        *[SourceFile("finemath-4plus", FINEMATH_REPO, FINEMATH_REVISION,
                     f"finemath-4plus/train-{i:05d}-of-00064.parquet")
          for i in _spread_indices(64, n_math, exclude=anneal_math)],
        *[SourceFile("opc-code", OPC_CODE_REPO, OPC_CODE_REVISION,
                     f"data/train-{i:05d}-of-00510.parquet")
          for i in _spread_indices(510, n_code, exclude=anneal_code)],
    ]


def v2_anneal_inputs(scale: float = 1.0) -> list[SourceFile]:
    """v2 Stage 2 WSD annealing mix (~4B tokens at scale=1.0, disjoint from v2_base_inputs):
    pure no-think high-density mix of cosmopedia-v2, finemath-4plus, opc-code, and clean
    no-think SmolTalk2 science/instruction/Q&A (no R1 `<think>` backtracking dumps).
    """
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    cosmo_pool = _spread_indices(104, 10)
    math_pool = _spread_indices(64, 12)
    code_pool = _spread_indices(510, 12)

    n_cosmo = max(1, min(len(cosmo_pool), round(6 * scale)))
    n_math = max(1, min(len(math_pool), round(7 * scale)))
    n_code = max(1, min(len(code_pool), round(6 * scale)))

    nothink_files = [
        *[f"SFT/OpenThoughts3_1.2M_no_think_no_think-{i:05d}-of-00003.parquet" for i in range(3)],
        "SFT/Mixture_of_Thoughts_science_no_think-00000-of-00001.parquet",
        *[f"SFT/OpenHermes_2.5_no_think-{i:05d}-of-00002.parquet" for i in range(2)],
    ]

    return [
        *[SourceFile("cosmopedia-v2", CORPUS_REPO, CORPUS_REVISION,
                     f"cosmopedia-v2/train-{cosmo_pool[k]:05d}-of-00104.parquet")
          for k in range(n_cosmo)],
        *[SourceFile("finemath-4plus", FINEMATH_REPO, FINEMATH_REVISION,
                     f"finemath-4plus/train-{math_pool[k]:05d}-of-00064.parquet")
          for k in range(n_math)],
        *[SourceFile("opc-code", OPC_CODE_REPO, OPC_CODE_REVISION,
                     f"data/train-{code_pool[k]:05d}-of-00510.parquet")
          for k in range(n_code)],
        *[SourceFile("smoltalk2-nothink", SMOLTALK2_REPO, SMOLTALK2_REVISION,
                     path, kind="messages", max_tokens=4096, max_think_tokens=0)
          for path in nothink_files],
    ]


V2_BASE_INPUTS = v2_base_inputs()
V2_ANNEAL_INPUTS = v2_anneal_inputs()


def fetch_corpus_file(source: str, filename: str, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        CORPUS_REPO, f"{source}/{filename}", repo_type="dataset", revision=CORPUS_REVISION, local_dir=str(dest)
    )
    return Path(path)


def fetch_source_file(sf: SourceFile, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        sf.repo, sf.path, repo_type="dataset", revision=sf.revision, local_dir=str(dest)
    )
    return Path(path)


def _render_mid_conversation(messages: list[dict], max_tokens: int | None, max_think_tokens: int | None) -> list[int] | None:
    """Render a conversation into chat token IDs for mid-training/annealing; None if skipped/too long.
    When `max_think_tokens == 0`, any `<think>...</think>` blocks are stripped so only clean direct
    answers remain (unclosed/malformed think tags are dropped)."""
    if not messages:
        return None
    valid_roles = {"system", "user", "assistant"}
    cleaned: list[dict] = []
    has_assistant = False
    for m in messages:
        role = m.get("role")
        if role not in valid_roles:
            return None
        content = m.get("content") or ""
        if role == "assistant":
            if ("<think>" in content) != ("</think>" in content):
                return None
            if max_think_tokens == 0:
                content = _THINK_RE.sub("", content).strip()
            elif max_think_tokens is not None:
                for match in _THINK_RE.finditer(content):
                    if len(encode([match.group(1)])[0]) > max_think_tokens:
                        return None
            if not content.strip():
                return None
            has_assistant = True
        cleaned.append({"role": role, "content": content})
    if not has_assistant:
        return None
    pieces = encode([f"{m['role']}\n{m['content']}" for m in cleaned] + ["\n"])
    newline = pieces[-1]
    ids: list[int] = []
    for piece in pieces[:-1]:
        ids += [IM_START_ID, *piece, IM_END_ID, *newline]
    if max_tokens is not None and len(ids) + 1 > max_tokens:
        return None
    return ids


def tokenize_jsonl(jsonl_path: Path, out_dir: Path, name: str, max_tokens: int | None = 4096) -> tuple[Path, Path, dict]:
    """Tokenize a local distilled JSONL file (`text` or `messages` rows) into EOS-terminated
    documents for annealing/pretraining. Always strips `<think>...</think>`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens_path, offsets_path = out_dir / f"{name}.tokens.bin", out_dir / f"{name}.offsets.npy"
    tmp_tokens, tmp_offsets = tokens_path.with_suffix(".bin.tmp"), offsets_path.with_suffix(".npy.tmp")
    offsets, total, skipped = [0], 0, 0
    encoded: list[list[int]] = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row.get("text"), str) and row["text"].strip():
                clean = _THINK_RE.sub("", row["text"]).strip()
                ids = encode([clean])[0] if clean else []
                if not ids or (max_tokens is not None and len(ids) + 1 > max_tokens):
                    skipped += 1
                    continue
                encoded.append(ids)
            elif isinstance(row.get("messages"), list):
                ids = _render_mid_conversation(row["messages"], max_tokens=max_tokens, max_think_tokens=0)
                if ids is None:
                    skipped += 1
                    continue
                encoded.append(ids)
            else:
                skipped += 1
    with open(tmp_tokens, "wb") as out:
        if encoded:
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


def tokenize_messages_parquet(
    parquet: Path,
    out_dir: Path,
    name: str,
    max_tokens: int | None = None,
    max_think_tokens: int | None = None,
) -> tuple[Path, Path, dict]:
    """Tokenize a `messages`-column parquet file (e.g. SmolTalk2 Mid) into EOS-terminated documents."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens_path, offsets_path = out_dir / f"{name}.tokens.bin", out_dir / f"{name}.offsets.npy"
    tmp_tokens, tmp_offsets = tokens_path.with_suffix(".bin.tmp"), offsets_path.with_suffix(".npy.tmp")
    offsets, total, skipped = [0], 0, 0
    parquet_file = pq.ParquetFile(parquet)
    with open(tmp_tokens, "wb") as out:
        for group in range(parquet_file.num_row_groups):
            rows = parquet_file.read_row_group(group, columns=["messages"]).column("messages").to_pylist()
            encoded = []
            for msgs in rows:
                ids = _render_mid_conversation(msgs, max_tokens=max_tokens, max_think_tokens=max_think_tokens)
                if ids is None:
                    skipped += 1
                else:
                    encoded.append(ids)
            if not encoded:
                continue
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


def stage1(
    store: Store,
    work: Path,
    inputs=PRETRAIN_INPUTS,
    fetch=None,
    log=print,
    upload: bool = True,
) -> list[dict]:
    """Tokenize every input not yet done. With upload=True (v1 default), uploads intermediates to
    `tokenized/` in `store`. With upload=False (`--local-mix`), keeps them on `work/tokenized/`
    only so `stage2(..., local_tokenized=True)` avoids the 2x Hugging Face storage peak.
    """
    done = []
    for raw in inputs:
        sf = _as_source_file(raw)
        remote = f"tokenized/{sf.source}/{sf.stem}"
        out_dir = work / "tokenized" / sf.source
        tokens, offsets = out_dir / f"{sf.stem}.tokens.bin", out_dir / f"{sf.stem}.offsets.npy"
        if upload and store.exists(f"{remote}.offsets.npy"):  # uploaded last, so its presence means done
            log(f"{sf.label}: already tokenized, skipping")
            continue
        if not upload and tokens.is_file() and offsets.is_file():
            log(f"{sf.label}: already tokenized on this disk, skipping")
            continue
        start = time.perf_counter()
        if tokens.is_file() and offsets.is_file():  # finished on this disk before an upload failed
            log(f"{sf.label}: already tokenized on this disk, uploading")
            ends = np.load(offsets)
            stats = {"documents": len(ends) - 1, "tokens": int(ends[-1]), "skipped_empty": None}
        else:
            log(f"{sf.label}: downloading")
            if sf.kind == "jsonl":
                parquet = Path(sf.path)
            elif fetch is None:
                parquet = fetch_source_file(sf, work / "download")
            elif isinstance(raw, SourceFile):
                parquet = fetch(sf, work / "download")
            else:
                parquet = fetch(raw[0], raw[1], work / "download")
            log(f"{sf.label}: tokenizing")
            if sf.kind == "jsonl":
                tokens, offsets, stats = tokenize_jsonl(parquet, out_dir, sf.stem, max_tokens=sf.max_tokens)
            elif sf.kind == "messages":
                tokens, offsets, stats = tokenize_messages_parquet(
                    parquet, out_dir, sf.stem, max_tokens=sf.max_tokens, max_think_tokens=sf.max_think_tokens
                )
            else:
                tokens, offsets, stats = tokenize_parquet(parquet, out_dir, sf.stem)
            if sf.kind != "jsonl":
                parquet.unlink()
        if upload:
            store.upload(tokens, f"{remote}.tokens.bin")
            store.upload(offsets, f"{remote}.offsets.npy")
        seconds = time.perf_counter() - start
        skipped = "" if stats["skipped_empty"] is None else f" ({stats['skipped_empty']} skipped)"
        log(f"{sf.label}: {stats['documents']:,} documents, {stats['tokens']:,} tokens"
            f"{skipped}, {seconds / 60:.1f} min")
        done.append({"input": sf.label, "repo": sf.repo, "revision": sf.revision, "seconds": round(seconds, 1), **stats})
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


def _fetch_stage1(store: Store, work: Path, source: str, stem: str, local_tokenized: bool = False) -> tuple[np.memmap, np.ndarray]:
    """The stage-1 files of one input, from local disk (or downloaded from the store)."""
    paths = []
    for suffix in (".tokens.bin", ".offsets.npy"):
        remote = f"tokenized/{source}/{stem}{suffix}"
        local = work / remote
        if local_tokenized and local.is_file():
            paths.append(local)
            continue
        if not (local.is_file() and local.stat().st_size == store.size(remote)):
            local = store.download(remote, work)
        paths.append(local)
    return np.memmap(paths[0], dtype="<u2", mode="r"), np.load(paths[1])


class _ShardWriter:
    """Writes documents back to back into shards of exactly `shard_tokens` tokens (the last one
    shorter), uploading shards in batches of `commit_batch` per Hub commit to stay well inside
    HF's 128 commits/hour limit, while skipping shards already in the store at the same size."""

    def __init__(self, store, work, prefix, split, shard_tokens, sources, log, commit_batch: int = 20):
        self.store, self.prefix, self.split = store, prefix, split
        self.shard_tokens, self.sources, self.log, self.commit_batch = shard_tokens, sources, log, commit_batch
        self.dir = work / prefix / split
        self.dir.mkdir(parents=True, exist_ok=True)
        self.buffer = np.empty(shard_tokens, dtype="<u2")
        self.used, self.per_source, self.shards = 0, dict.fromkeys(sources, 0), []
        self._pending: list[tuple[Path, str]] = []

    def add(self, tokens: np.ndarray, source: str) -> None:
        while len(tokens):
            take = min(len(tokens), self.shard_tokens - self.used)
            self.buffer[self.used : self.used + take] = tokens[:take]
            self.used += take
            self.per_source[source] += take
            tokens = tokens[take:]
            if self.used == self.shard_tokens:
                self.flush()

    def _commit_pending(self) -> None:
        if not self._pending:
            return
        first, last = self._pending[0][1], self._pending[-1][1]
        msg = f"Add {first}" if len(self._pending) == 1 else f"Add {len(self._pending)} shards ({first} .. {last})"
        if hasattr(self.store, "upload_many"):
            self.store.upload_many(self._pending, message=msg)
        else:
            for local, remote in self._pending:
                self.store.upload(local, remote)
        for local, _ in self._pending:
            local.unlink(missing_ok=True)
        self._pending.clear()

    def flush(self, final: bool = False) -> None:
        if self.used > 0:
            name = f"{len(self.shards):05d}.bin"
            remote, local = f"{self.prefix}/{self.split}/{name}", self.dir / name
            data = self.buffer[: self.used].tobytes()
            if self.store.size(remote) != len(data):
                local.write_bytes(data)
                self._pending.append((local, remote))
                if len(self._pending) >= self.commit_batch:
                    self._commit_pending()
            self.shards.append({"file": remote, "tokens": self.used, "sha256": hashlib.sha256(data).hexdigest(),
                                "tokens_per_source": dict(self.per_source)})
            self.log(f"  {remote}: {self.used:,} tokens")
            self.used, self.per_source = 0, dict.fromkeys(self.sources, 0)
        if final:
            self._commit_pending()


def stage2(
    store: Store,
    work: Path,
    inputs=PRETRAIN_INPUTS,
    seed=SEED,
    val_tokens=VAL_TOKENS,
    shard_tokens=SHARD_TOKENS,
    log=print,
    prefix: str = "pretrain",
    local_tokenized: bool = False,
) -> dict:
    """Shuffle every document of every input together, split off validation, write the shards.

    The result depends only on the stage-1 files and the seed, so a rerun after a disconnect
    rebuilds identical shards and skips the ones already uploaded. The manifest goes up last.
    """
    start = time.perf_counter()
    source_files = [_as_source_file(raw) for raw in inputs]

    def _has_input(sf: SourceFile) -> bool:
        remote = f"tokenized/{sf.source}/{sf.stem}.offsets.npy"
        if local_tokenized and (work / remote).is_file() and (work / f"tokenized/{sf.source}/{sf.stem}.tokens.bin").is_file():
            return True
        return store.exists(remote)

    missing = [sf.label for sf in source_files if not _has_input(sf)]
    if missing:
        raise FileNotFoundError("stage 1 (tokenize) hasn't finished these inputs: " + ", ".join(missing))

    tokens, offsets = zip(*(_fetch_stage1(store, work, sf.source, sf.stem, local_tokenized=local_tokenized) for sf in source_files))
    sources = sorted({sf.source for sf in source_files})
    source_of = [sf.source for sf in source_files]
    counts = [len(o) - 1 for o in offsets]
    order = shuffle_order(seed, counts)
    first_doc = np.concatenate([[0], np.cumsum(counts)])
    lengths = np.concatenate([np.diff(o) for o in offsets])[first_doc[order[:, 0]] + order[:, 1]]
    n_val = min(int(np.searchsorted(np.cumsum(lengths), val_tokens)) + 1, len(order))
    log(f"{len(order):,} documents, {int(lengths.sum()):,} tokens; validation: the first {n_val:,} documents")

    splits = {}
    for split, part in (("val", order[:n_val]), ("train", order[n_val:])):
        writer = _ShardWriter(store, work, prefix, split, shard_tokens, sources, log)
        for i, d in part:
            writer.add(tokens[i][offsets[i][d] : offsets[i][d + 1]], source_of[i])
        writer.flush(final=True)
        per_source = {s: sum(sh["tokens_per_source"][s] for sh in writer.shards) for s in sources}
        splits[split] = {"documents": len(part), "tokens": sum(per_source.values()),
                         "tokens_per_source": per_source, "shards": writer.shards}

    repos = {(sf.repo, sf.revision) for sf in source_files}
    if repos == {(CORPUS_REPO, CORPUS_REVISION)}:
        source_meta: dict = {"repo": CORPUS_REPO, "revision": CORPUS_REVISION, "files": [sf.label for sf in source_files]}
    else:
        source_meta = {"files": [asdict(sf) for sf in source_files]}

    manifest = {
        "format": "fishgpt-pretrain-v1",
        "prefix": prefix,
        "dtype": "uint16",
        "eos_id": EOS_ID,
        "seed": seed,
        "tokenizer": tokenizer_info(),
        "source": source_meta,
        "git_commit": _git_commit(),
        "splits": splits,
    }
    local = work / prefix / "manifest.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    store.upload(local, f"{prefix}/manifest.json")
    append_run_log(store, work, f"{prefix}/run_log.json", {
        "command": "mix", "prefix": prefix, "seconds": round(time.perf_counter() - start, 1),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    return manifest


def archive_and_purge_v1(store: Store, work: Path, log=print) -> list[str]:
    """Preserve tiny v1 JSON manifests/run logs under `history/v1/` before permanently purging
    the v1 `pretrain/` (and any leftover `tokenized/`) binary shards to free HF storage for v2."""
    archived: list[str] = []
    for remote in ("pretrain/manifest.json", "pretrain/run_log.json", "chat/manifest.json", "chat/run_log.json"):
        if store.exists(remote):
            dest_remote = f"history/v1/{remote.replace('/', '-')}"
            if not store.exists(dest_remote):
                local = store.download(remote, work / "archive")
                store.upload(local, dest_remote)
                log(f"archived {remote} -> {dest_remote}")
            archived.append(dest_remote)
    for folder in ("pretrain", "tokenized"):
        if store.list_files(folder):
            log(f"purging {folder}/ (including large-file history)")
            store.delete_folder(folder)
    return archived
