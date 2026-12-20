"""Training batches: the pretraining token stream, and chat conversations packed into rows.

Both streams are deterministic and remember exactly where they are (state_dict and
load_state_dict). A run resumed from a checkpoint therefore sees the same batches it would
have seen without stopping.

Each next_batch() returns (ids, mask): ids is [rows, seq_len] int64, and mask marks the tokens
to learn (None for pretraining, where every token counts).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Callable

import numpy as np
import torch

from ..data.shards import fetch as fetch_checked, read_tokens
from ..data.tokenizer import EOS_ID


class ShardPrefetcher:
    """Sliding-window background shard downloader for large pretraining corpora.

    Keeps at most `prefetch` upcoming shards (plus the current one) on local disk so a 160-shard
    (32 GB) run starts in seconds instead of idling the GPU for minutes on every Colab reconnect.
    Shares `hub_lock` with Checkpoints so downloads never race a Hub history rewrite.
    """

    def __init__(
        self,
        store,
        work: Path,
        shards: list[dict],
        prefetch: int = 3,
        hub_lock: threading.Lock | None = None,
        evict: bool = True,
    ):
        self.store, self.work, self.shards = store, Path(work), list(shards)
        self.prefetch = max(1, prefetch)
        self._hub_lock = hub_lock
        self._evict = evict
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._futures: dict[int, Future[Path]] = {}
        self._paths: dict[int, Path] = {}
        self._lock = threading.Lock()

    def _download(self, index: int) -> Path:
        if self._hub_lock is not None:
            with self._hub_lock:
                return fetch_checked(self.store, self.work, self.shards[index])
        return fetch_checked(self.store, self.work, self.shards[index])

    def _schedule(self, index: int) -> Future[Path]:
        with self._lock:
            fut = self._futures.get(index)
            if fut is None:
                fut = self._pool.submit(self._download, index)
                self._futures[index] = fut
            return fut

    def fetch(self, index: int) -> Path:
        n = len(self.shards)
        fut = self._schedule(index)
        for offset in range(1, min(self.prefetch, n)):
            self._schedule((index + offset) % n)
        path = fut.result()
        with self._lock:
            self._paths[index] = path
            if self._evict and n > self.prefetch + 1:
                keep = {(index + offset) % n for offset in range(self.prefetch)} | {(index - 1) % n}
                for old in [k for k in list(self._paths) if k not in keep]:
                    self._paths.pop(old).unlink(missing_ok=True)
                    self._futures.pop(old, None)
        return path

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)


class PretrainStream:
    """Reads the shards in order, one contiguous run of rows x seq_len tokens per batch.

    The shards were already shuffled document by document when they were made, so reading
    them in order is enough. A shard's last few tokens, too few for a whole batch, are
    skipped: under 0.1% of a 100M-token shard. After the last shard, the next epoch starts
    again at shard 0. `fetch(i)` returns shard i's local file; it is called only when the
    stream reaches that shard.
    """

    def __init__(self, shard_tokens: list[int], fetch: Callable[[int], Path], seq_len: int, rows: int,
                 return_doc_ids: bool = False):
        self.shard_tokens, self.fetch, self.seq_len, self.rows = list(shard_tokens), fetch, seq_len, rows
        self.return_doc_ids = return_doc_ids
        self.batch = rows * seq_len
        if all(n < self.batch for n in self.shard_tokens):
            raise ValueError(f"no shard holds one batch of {self.batch:,} tokens")
        self.epoch = self.shard = self.offset = 0
        self._open: tuple[int, np.ndarray] | None = None

    @property
    def tokens_per_epoch(self) -> int:
        return sum(n // self.batch * self.batch for n in self.shard_tokens)

    def next_batch(self) -> tuple:
        while self.offset + self.batch > self.shard_tokens[self.shard]:
            self.shard, self.offset = self.shard + 1, 0
            if self.shard == len(self.shard_tokens):
                self.shard, self.epoch = 0, self.epoch + 1
        tokens = np.asarray(self._tokens(self.shard)[self.offset:self.offset + self.batch], dtype=np.int64)
        self.offset += self.batch
        ids = torch.from_numpy(tokens).view(self.rows, self.seq_len)
        if not self.return_doc_ids:
            return ids, None
        from ..model import doc_ids_from_eos

        return ids, None, doc_ids_from_eos(ids, EOS_ID)

    def _tokens(self, i: int) -> np.ndarray:
        if self._open is None or self._open[0] != i:
            tokens = read_tokens(self.fetch(i))
            if len(tokens) != self.shard_tokens[i]:
                raise ValueError(f"shard {i} has {len(tokens):,} tokens, the manifest says {self.shard_tokens[i]:,}")
            self._open = (i, tokens)
        return self._open[1]

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "shard": self.shard, "offset": self.offset}

    def load_state_dict(self, state: dict) -> None:
        self.epoch, self.shard, self.offset = state["epoch"], state["shard"], state["offset"]


def pack(lengths: np.ndarray, capacity: int) -> list[list[int]]:
    """Best-fit decreasing: longest item first, each into the open row with the least room
    that still fits it (or a new row). Returns the rows as lists of item indices."""
    rows: list[list[int]] = []
    by_room: list[list[int]] = [[] for _ in range(capacity + 1)]  # open rows, by how much room is left
    has_room = np.zeros(capacity + 1, dtype=bool)
    for i in np.argsort(-np.asarray(lengths), kind="stable"):
        need = int(lengths[i])
        if not 0 < need <= capacity:
            raise ValueError(f"item {i} has length {need}; rows hold 1 to {capacity}")
        room = need + int(np.argmax(has_room[need:]))
        if has_room[room]:
            r = by_room[room].pop()
            has_room[room] = bool(by_room[room])
        else:
            r, room = len(rows), capacity
            rows.append([])
        rows[r].append(int(i))
        by_room[room - need].append(r)
        has_room[room - need] = True
    return rows


class ChatStream:
    """Whole conversations packed into rows of seq_len tokens, `rows` rows per batch.

    The conversations are packed once (see pack), so a row is rarely more than a few percent
    padding. A conversation longer than a row keeps its first seq_len tokens. Padding is
    `pad_id` with mask 0. Each epoch visits the rows in a new order, from (seed, epoch); with
    shuffle=False they come in packing order (for evaluation). Rows that don't fill a whole
    last batch wait for the next epoch's order.
    """

    def __init__(self, tokens: np.ndarray, mask: np.ndarray, offsets: np.ndarray, seq_len: int, rows: int,
                 seed: int = 0, shuffle: bool = True, pad_id: int = EOS_ID, return_doc_ids: bool = False):
        self.tokens, self.mask, self.offsets = tokens, mask, np.asarray(offsets, dtype=np.int64)
        self.seq_len, self.rows, self.seed, self.shuffle, self.pad_id = seq_len, rows, seed, shuffle, pad_id
        self.return_doc_ids = return_doc_ids
        lengths = np.diff(self.offsets)
        self.truncated = int((lengths > seq_len).sum())
        self.packs = pack(np.minimum(lengths, seq_len), seq_len)
        if len(self.packs) < rows:
            raise ValueError(f"only {len(self.packs)} rows of conversations; a batch needs {rows}")
        self.epoch = self.position = 0
        self._order: tuple[int, np.ndarray] | None = None

    @property
    def tokens_per_epoch(self) -> int:
        return len(self.packs) // self.rows * self.rows * self.seq_len

    def next_batch(self) -> tuple:
        if self.position + self.rows > len(self.packs) // self.rows * self.rows:
            self.epoch, self.position = self.epoch + 1, 0
        ids = np.full((self.rows, self.seq_len), self.pad_id, dtype=np.int64)
        mask = np.zeros((self.rows, self.seq_len), dtype=bool)
        doc_ids = np.zeros((self.rows, self.seq_len), dtype=np.int64) if self.return_doc_ids else None
        for r, p in enumerate(self._rows_in_order()[self.position:self.position + self.rows]):
            at, seg = 0, 0
            for c in self.packs[p]:
                start = int(self.offsets[c])
                n = min(int(self.offsets[c + 1]) - start, self.seq_len)
                ids[r, at:at + n] = self.tokens[start:start + n]
                mask[r, at:at + n] = self.mask[start:start + n]
                if doc_ids is not None:
                    doc_ids[r, at:at + n] = seg
                    seg += 1
                at += n
            if doc_ids is not None and at < self.seq_len:
                doc_ids[r, at:] = seg  # isolate trailing padding from the last real conversation
        self.position += self.rows
        if doc_ids is None:
            return torch.from_numpy(ids), torch.from_numpy(mask)
        return torch.from_numpy(ids), torch.from_numpy(mask), torch.from_numpy(doc_ids)

    def _rows_in_order(self) -> np.ndarray:
        if self._order is None or self._order[0] != self.epoch:
            n = len(self.packs)
            order = np.random.default_rng([self.seed, self.epoch]).permutation(n) if self.shuffle else np.arange(n)
            self._order = (self.epoch, order)
        return self._order[1]

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "position": self.position}

    def load_state_dict(self, state: dict) -> None:
        self.epoch, self.position = state["epoch"], state["position"]
