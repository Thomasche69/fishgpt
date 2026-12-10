"""Training batches: the pretraining token stream, and chat conversations packed into rows.

Both streams are deterministic and remember exactly where they are (state_dict and
load_state_dict). A run resumed from a checkpoint therefore sees the same batches it would
have seen without stopping.

Each next_batch() returns (ids, mask): ids is [rows, seq_len] int64, and mask marks the tokens
to learn (None for pretraining, where every token counts).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch

from ..data.shards import read_tokens
from ..data.tokenizer import EOS_ID


class PretrainStream:
    """Reads the shards in order, one contiguous run of rows x seq_len tokens per batch.

    The shards were already shuffled document by document when they were made, so reading
    them in order is enough. A shard's last few tokens, too few for a whole batch, are
    skipped: under 0.1% of a 100M-token shard. After the last shard, the next epoch starts
    again at shard 0. `fetch(i)` returns shard i's local file; it is called only when the
    stream reaches that shard.
    """

    def __init__(self, shard_tokens: list[int], fetch: Callable[[int], Path], seq_len: int, rows: int):
        self.shard_tokens, self.fetch, self.seq_len, self.rows = list(shard_tokens), fetch, seq_len, rows
        self.batch = rows * seq_len
        if all(n < self.batch for n in self.shard_tokens):
            raise ValueError(f"no shard holds one batch of {self.batch:,} tokens")
        self.epoch = self.shard = self.offset = 0
        self._open: tuple[int, np.ndarray] | None = None

    @property
    def tokens_per_epoch(self) -> int:
        return sum(n // self.batch * self.batch for n in self.shard_tokens)

    def next_batch(self) -> tuple[torch.Tensor, None]:
        while self.offset + self.batch > self.shard_tokens[self.shard]:
            self.shard, self.offset = self.shard + 1, 0
            if self.shard == len(self.shard_tokens):
                self.shard, self.epoch = 0, self.epoch + 1
        tokens = np.asarray(self._tokens(self.shard)[self.offset:self.offset + self.batch], dtype=np.int64)
        self.offset += self.batch
        return torch.from_numpy(tokens).view(self.rows, self.seq_len), None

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
                 seed: int = 0, shuffle: bool = True, pad_id: int = EOS_ID):
        self.tokens, self.mask, self.offsets = tokens, mask, np.asarray(offsets, dtype=np.int64)
        self.seq_len, self.rows, self.seed, self.shuffle, self.pad_id = seq_len, rows, seed, shuffle, pad_id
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

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.position + self.rows > len(self.packs) // self.rows * self.rows:
            self.epoch, self.position = self.epoch + 1, 0
        ids = np.full((self.rows, self.seq_len), self.pad_id, dtype=np.int64)
        mask = np.zeros((self.rows, self.seq_len), dtype=bool)
        for r, p in enumerate(self._rows_in_order()[self.position:self.position + self.rows]):
            at = 0
            for c in self.packs[p]:
                start = int(self.offsets[c])
                n = min(int(self.offsets[c + 1]) - start, self.seq_len)
                ids[r, at:at + n] = self.tokens[start:start + n]
                mask[r, at:at + n] = self.mask[start:start + n]
                at += n
        self.position += self.rows
        return torch.from_numpy(ids), torch.from_numpy(mask)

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
