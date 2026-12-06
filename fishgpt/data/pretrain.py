"""Pretraining data: FineWeb-Edu and Cosmopedia, tokenized, shuffled and cut into shards.

Stage 1 turns each corpus file into two files, uploaded to the dataset repo as soon as they're
done, so a disconnect loses at most one file's work:

    tokenized/<source>/<stem>.tokens.bin    uint16, every document followed by <|endoftext|>
    tokenized/<source>/<stem>.offsets.npy   int64, document i is tokens[offsets[i]:offsets[i+1]]

Stage 2 (below) shuffles all documents together and writes the training and validation shards.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .hub import Store
from .tokenizer import EOS_ID, encode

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
        log(f"{source}/{filename}: downloading")
        parquet = fetch(source, filename, work / "download")
        log(f"{source}/{filename}: tokenizing")
        tokens, offsets, stats = tokenize_parquet(parquet, work / "tokenized" / source, stem)
        parquet.unlink()
        store.upload(tokens, f"{remote}.tokens.bin")
        store.upload(offsets, f"{remote}.offsets.npy")
        seconds = time.perf_counter() - start
        log(f"{source}/{filename}: {stats['documents']:,} documents, {stats['tokens']:,} tokens "
            f"({stats['skipped_empty']} empty skipped), {seconds / 60:.1f} min")
        done.append({"input": f"{source}/{filename}", "seconds": round(seconds, 1), **stats})
    return done
