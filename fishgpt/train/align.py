"""Stage 4 preference alignment: SimPO (default), DPO, and APO-zero with packed doc-isolated batches.

All three objectives operate on `(chosen, rejected)` pairs packed in parallel rows of `seq_len`
tokens with strict 1-to-1 pair indexing and document isolation across packed boundaries:

- **SimPO** (Meng et al., 2024; default, reference-free):
      L = -log sigma(beta * (mean_logp(y_w|x) - mean_logp(y_l|x)) - gamma)
          + nll_weight * (-mean_logp(y_w|x))
  Uses zero extra VRAM for a reference model, avoids length bias via length normalization, and
  keeps fluency anchored via the chosen NLL term.

- **DPO** (Rafailov et al., 2023; frozen SFT reference model):
      r_w = beta * (logp(y_w|x) - logp_ref(y_w|x))
      r_l = beta * (logp(y_l|x) - logp_ref(y_l|x))
      L = -log sigma(r_w - r_l) + nll_weight * (-mean_logp(y_w|x))

- **APO-zero** (D'Oosterlinck et al., 2024; anchored preference optimization):
      L = sigma(-r_w) + sigma(r_l) + nll_weight * (-mean_logp(y_w|x))
  Equivalent to `1 - sigma(r_w) + sigma(r_l)` (identical gradient to `-sigma(r_w) + sigma(r_l)`,
  shifted into `(0, 2)` so loss stays strictly positive and decreases toward 0). Explicitly
  increases chosen likelihood and decreases rejected likelihood separately, preventing DPO's
  simultaneous likelihood collapse.

Each optimizer step processes `batch_tokens` packed tokens per side (`2 * batch_tokens` forward
tokens across chosen and rejected). Micro-batches are weighted by their valid pair count so
gradient accumulation is mathematically identical to one large batch of all pairs in the step.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from ..config import saved_config
from ..data.tokenizer import EOS_ID
from ..model import IGNORE, FishGPT, cu_seqlens_from_doc_ids
from ..moe import balance_loss, expert_counts, router_z_loss
from .checkpoint import Checkpoints
from .loader import pack
from .loop import _git_commit, _to_device, _whole, autocast, expert_shares
from .optim import build_optimizers, build_schedulers, split_parameters
from .plot import plot_run

ALIGN_LOSSES = ("simpo", "dpo", "apo_zero")
DEFAULT_BETA = {"simpo": 2.0, "dpo": 0.1, "apo_zero": 0.1}


@dataclass
class AlignConfig:
    stage: str = "align"
    align_loss: str = "simpo"          # "simpo" (reference-free), "dpo", or "apo_zero"
    beta: float | None = None          # None -> 2.0 for simpo, 0.1 for dpo / apo_zero
    gamma: float = 0.5                 # SimPO target reward margin
    nll_weight: float = 0.1            # SFT/NLL anchor on chosen response (0 disables)
    seq_len: int = 4096
    micro_batch: int = 4               # rows per side (4 x 4096 x 2 sides = 32,768 tokens/micro-batch)
    batch_tokens: int = 65536          # packed tokens per side per optimizer step
    epochs: float = 1.0
    tokens: int | None = None          # optional token cap (per side), rounded down to whole steps
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_steps: int = 50
    decay_fraction: float = 0.2
    lr_schedule: str = "wsd"
    grad_clip: float = 1.0
    mtp_weight: float = 0.0
    isolate_docs: bool = True
    eval_every: int = 100
    eval_batches: int = 32
    log_every: int = 10
    save_every_minutes: float = 20.0
    max_minutes: float | None = None
    stop_at_step: int | None = None
    seed: int = 0
    compile: bool | None = None

    def __post_init__(self) -> None:
        if self.stage != "align":
            raise ValueError(f"AlignConfig stage must be 'align', not {self.stage!r}")
        if self.align_loss not in ALIGN_LOSSES:
            raise ValueError(f"align_loss must be one of {ALIGN_LOSSES}, not {self.align_loss!r}")
        if self.beta is None:
            self.beta = DEFAULT_BETA[self.align_loss]
        if self.beta <= 0:
            raise ValueError(f"beta must be > 0, not {self.beta}")
        if self.gamma < 0:
            raise ValueError(f"gamma must be >= 0, not {self.gamma}")
        if self.nll_weight < 0:
            raise ValueError(f"nll_weight must be >= 0, not {self.nll_weight}")
        if self.lr_schedule not in ("wsd", "constant", "decay"):
            raise ValueError(f"lr_schedule must be wsd, constant or decay, not {self.lr_schedule!r}")
        if self.batch_tokens % (self.micro_batch * self.seq_len):
            raise ValueError(
                f"batch_tokens {self.batch_tokens:,} isn't a whole number of micro-batches "
                f"of {self.micro_batch} x {self.seq_len} tokens"
            )
        if self.epochs <= 0 or not 0 < self.decay_fraction <= 1:
            raise ValueError("epochs must be > 0 and decay_fraction in (0, 1]")
        if self.tokens is not None and self.tokens < self.batch_tokens:
            raise ValueError(f"tokens {self.tokens:,} is under one step of {self.batch_tokens:,} tokens")
        if self.mtp_weight != 0:
            raise ValueError("alignment does not use MTP (--mtp-weight must be 0)")

    @property
    def accumulation(self) -> int:
        return self.batch_tokens // (self.micro_batch * self.seq_len)

    @property
    def needs_ref(self) -> bool:
        return self.align_loss in ("dpo", "apo_zero")


ALIGN_FIXED = (
    "stage", "align_loss", "beta", "gamma", "nll_weight", "seq_len", "micro_batch", "batch_tokens",
    "epochs", "tokens", "lr", "weight_decay", "warmup_steps", "decay_fraction", "lr_schedule",
    "grad_clip", "isolate_docs", "seed",
)


# ---- packed paired preference loader ----------------------------------------------------------


@dataclass
class PrefBatch:
    c_ids: torch.Tensor       # [rows, seq_len] int64
    c_mask: torch.Tensor      # [rows, seq_len] bool
    c_pair_ids: torch.Tensor  # [rows, seq_len] int64; 0..n_pairs-1 for real pairs, n_pairs for padding
    r_ids: torch.Tensor       # [rows, seq_len] int64
    r_mask: torch.Tensor      # [rows, seq_len] bool
    r_pair_ids: torch.Tensor  # [rows, seq_len] int64; 0..n_pairs-1 for real pairs, n_pairs for padding
    n_pairs: int


def collate_pref_batches(batches: list[PrefBatch]) -> PrefBatch:
    """Stack multiple PrefBatches along the batch dimension while keeping pair IDs disjoint."""
    total_pairs = sum(b.n_pairs for b in batches)
    c_ids, c_mask, c_pids = [], [], []
    r_ids, r_mask, r_pids = [], [], []
    offset = 0
    for b in batches:
        c_ids.append(b.c_ids)
        c_mask.append(b.c_mask)
        c_pids.append(torch.where(b.c_pair_ids < b.n_pairs, b.c_pair_ids + offset, total_pairs))
        r_ids.append(b.r_ids)
        r_mask.append(b.r_mask)
        r_pids.append(torch.where(b.r_pair_ids < b.n_pairs, b.r_pair_ids + offset, total_pairs))
        offset += b.n_pairs
    return PrefBatch(
        c_ids=torch.cat(c_ids, dim=0),
        c_mask=torch.cat(c_mask, dim=0),
        c_pair_ids=torch.cat(c_pids, dim=0),
        r_ids=torch.cat(r_ids, dim=0),
        r_mask=torch.cat(r_mask, dim=0),
        r_pair_ids=torch.cat(r_pids, dim=0),
        n_pairs=total_pairs,
    )


class PrefStream:
    """Preference pairs packed jointly into parallel `chosen` and `rejected` rows of `seq_len`.

    Every pair in a pack appears in both the chosen and rejected rows of the same micro-batch
    with identical global `pair_id` (`0..n_pairs-1`). Trailing padding gets `pair_id = n_pairs`
    and `mask = False`, keeping every real sequence isolated when `isolate_docs=True`.
    Deterministic across restarts via `state_dict()` / `load_state_dict()`.
    """

    def __init__(
        self,
        c_tokens: np.ndarray,
        c_mask: np.ndarray,
        c_offsets: np.ndarray,
        r_tokens: np.ndarray,
        r_mask: np.ndarray,
        r_offsets: np.ndarray,
        seq_len: int,
        rows: int,
        seed: int = 0,
        shuffle: bool = True,
        pad_id: int = EOS_ID,
    ):
        self.c_tokens, self.c_mask = c_tokens, c_mask
        self.c_offsets = np.asarray(c_offsets, dtype=np.int64)
        self.r_tokens, self.r_mask = r_tokens, r_mask
        self.r_offsets = np.asarray(r_offsets, dtype=np.int64)
        self.seq_len, self.rows, self.seed, self.shuffle, self.pad_id = seq_len, rows, seed, shuffle, pad_id

        c_lengths = np.diff(self.c_offsets)
        r_lengths = np.diff(self.r_offsets)
        if len(c_lengths) != len(r_lengths) or len(c_lengths) == 0:
            raise ValueError(f"mismatched or empty preference offsets: {len(c_lengths)} chosen vs {len(r_lengths)} rejected")
        joint = np.maximum(c_lengths, r_lengths)
        self.num_pairs = len(c_lengths)
        self.truncated = int((joint > seq_len).sum())
        self.packs = pack(np.minimum(joint, seq_len), seq_len)
        if len(self.packs) < rows:
            raise ValueError(f"only {len(self.packs)} packed rows of preference pairs; a batch needs {rows}")
        self.epoch = self.position = 0
        self._order: tuple[int, np.ndarray] | None = None

    @property
    def tokens_per_epoch(self) -> int:
        return len(self.packs) // self.rows * self.rows * self.seq_len

    def next_batch(self) -> PrefBatch:
        usable = len(self.packs) // self.rows * self.rows
        if self.position + self.rows > usable:
            self.epoch, self.position = self.epoch + 1, 0
        selected = self._rows_in_order()[self.position:self.position + self.rows]
        n_pairs = sum(len(self.packs[p]) for p in selected)

        c_ids = np.full((self.rows, self.seq_len), self.pad_id, dtype=np.int64)
        c_mask = np.zeros((self.rows, self.seq_len), dtype=bool)
        c_pids = np.full((self.rows, self.seq_len), n_pairs, dtype=np.int64)
        r_ids = np.full((self.rows, self.seq_len), self.pad_id, dtype=np.int64)
        r_mask = np.zeros((self.rows, self.seq_len), dtype=bool)
        r_pids = np.full((self.rows, self.seq_len), n_pairs, dtype=np.int64)

        g = 0
        for row_idx, p in enumerate(selected):
            c_at, r_at = 0, 0
            for pair_idx in self.packs[p]:
                ca = int(self.c_offsets[pair_idx])
                cn = min(int(self.c_offsets[pair_idx + 1]) - ca, self.seq_len - c_at)
                c_ids[row_idx, c_at:c_at + cn] = self.c_tokens[ca:ca + cn]
                c_mask[row_idx, c_at:c_at + cn] = self.c_mask[ca:ca + cn]
                c_pids[row_idx, c_at:c_at + cn] = g
                c_at += cn

                ra = int(self.r_offsets[pair_idx])
                rn = min(int(self.r_offsets[pair_idx + 1]) - ra, self.seq_len - r_at)
                r_ids[row_idx, r_at:r_at + rn] = self.r_tokens[ra:ra + rn]
                r_mask[row_idx, r_at:r_at + rn] = self.r_mask[ra:ra + rn]
                r_pids[row_idx, r_at:r_at + rn] = g
                r_at += rn

                g += 1

        self.position += self.rows
        return PrefBatch(
            c_ids=torch.from_numpy(c_ids),
            c_mask=torch.from_numpy(c_mask),
            c_pair_ids=torch.from_numpy(c_pids),
            r_ids=torch.from_numpy(r_ids),
            r_mask=torch.from_numpy(r_mask),
            r_pair_ids=torch.from_numpy(r_pids),
            n_pairs=n_pairs,
        )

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


# ---- chunked per-pair log-probabilities and preference losses ---------------------------------


def _side_pair_counts(mask: torch.Tensor, pair_ids: torch.Tensor, n_pairs: int) -> torch.Tensor:
    if n_pairs == 0 or mask.shape[1] <= 1:
        return torch.zeros(n_pairs, dtype=torch.int64)
    keep = mask[:, 1:].bool() & (pair_ids[:, 1:] == pair_ids[:, :-1]) & (pair_ids[:, 1:] < n_pairs)
    return torch.bincount(pair_ids[:, 1:][keep], minlength=n_pairs)


def valid_pair_count(batch: PrefBatch) -> int:
    """Count pairs in `batch` that have at least one scored target token on BOTH sides."""
    c_cnt = _side_pair_counts(batch.c_mask, batch.c_pair_ids, batch.n_pairs)
    r_cnt = _side_pair_counts(batch.r_mask, batch.r_pair_ids, batch.n_pairs)
    return int(((c_cnt > 0) & (r_cnt > 0)).sum())


def _token_logp_chunk(h_chunk: torch.Tensor, weight: torch.Tensor, targets_chunk: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h_chunk, weight)
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    return -F.cross_entropy(logits, targets_chunk, reduction="none", ignore_index=IGNORE)


def _forward_trunk_dense(model: FishGPT, ids: torch.Tensor, doc_ids: torch.Tensor | None,
                         cu_seqlens: torch.Tensor | None) -> torch.Tensor:
    h, _ = model._trunk(ids, router_logits=None, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
    return model.norm(h)


def _forward_trunk_moe(model: FishGPT, ids: torch.Tensor, doc_ids: torch.Tensor | None,
                       cu_seqlens: torch.Tensor | None) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    router_logits: list[torch.Tensor] = []
    h, _ = model._trunk(ids, router_logits=router_logits, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
    return model.norm(h), tuple(router_logits)


def sequence_logprobs(
    model: FishGPT,
    ids: torch.Tensor,
    mask: torch.Tensor,
    pair_ids: torch.Tensor,
    n_pairs: int,
    *,
    isolate_docs: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    trunk_fn=None,
    chunk_tokens: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compute per-pair summed response log-probabilities and scored token counts.

    Only projects hidden states at masked response positions (`mask == 1`), in activation-
    checkpointed chunks of `chunk_tokens`, so `[B, T, V]` logits are never materialized.
    Returns `(sum_logp [n_pairs], tok_count [n_pairs], moe_dict)`.
    """
    doc_ids = pair_ids if isolate_docs else None
    is_moe = model.config.num_experts > 0
    if trunk_fn is not None:
        if is_moe:
            h_norm, router_logits = trunk_fn(ids, doc_ids, cu_seqlens)
        else:
            h_norm, router_logits = trunk_fn(ids, doc_ids, cu_seqlens), None
    else:
        if is_moe:
            h_norm, router_logits = _forward_trunk_moe(model, ids, doc_ids, cu_seqlens)
        else:
            h_norm, router_logits = _forward_trunk_dense(model, ids, doc_ids, cu_seqlens), None

    h_pred = h_norm[:, :-1].reshape(-1, h_norm.shape[-1])
    targets = ids[:, 1:].reshape(-1)
    t_pairs = pair_ids[:, 1:].reshape(-1)
    keep = (
        mask[:, 1:].bool()
        & (pair_ids[:, 1:] == pair_ids[:, :-1])
        & (pair_ids[:, 1:] < n_pairs)
    ).reshape(-1)
    active_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)

    sum_logp = h_norm.new_zeros(n_pairs, dtype=torch.float32)
    tok_count = h_norm.new_zeros(n_pairs, dtype=torch.float32)
    if active_idx.numel() > 0:
        weight = model.embed_tokens.weight if model.lm_head is None else model.lm_head.weight
        h_act = h_pred.index_select(0, active_idx)
        t_act = targets.index_select(0, active_idx)
        p_act = t_pairs.index_select(0, active_idx)

        from torch.utils.checkpoint import checkpoint

        use_ckpt = torch.is_grad_enabled()
        for start in range(0, active_idx.numel(), chunk_tokens):
            end = start + chunk_tokens
            if use_ckpt:
                lp = checkpoint(_token_logp_chunk, h_act[start:end], weight, t_act[start:end], use_reentrant=False)
            else:
                lp = _token_logp_chunk(h_act[start:end], weight, t_act[start:end])
            sum_logp = sum_logp.scatter_add(0, p_act[start:end], lp)
        tok_count = tok_count.scatter_add(0, p_act, torch.ones_like(p_act, dtype=torch.float32))

    moe: dict = {}
    if router_logits:
        rl = list(router_logits)
        top_k = model.config.num_experts_per_tok
        bal = balance_loss(rl, top_k)
        moe["aux_loss"] = model.config.router_aux_loss_coef * bal
        moe["balance"] = bal.detach()
        moe["expert_counts"] = expert_counts(rl, top_k)
        if model.config.router_z_loss_coef > 0:
            z = router_z_loss(rl)
            moe["aux_loss"] = moe["aux_loss"] + model.config.router_z_loss_coef * z
            moe["z_loss"] = z.detach()
    return sum_logp, tok_count, moe


def preference_loss(
    c_sum: torch.Tensor,
    c_cnt: torch.Tensor,
    r_sum: torch.Tensor,
    r_cnt: torch.Tensor,
    *,
    loss_type: str = "simpo",
    beta: float = 2.0,
    gamma: float = 0.5,
    nll_weight: float = 0.1,
    ref_c_sum: torch.Tensor | None = None,
    ref_r_sum: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute SimPO, DPO, or APO-zero preference loss + NLL anchor over valid pairs.

    Returns `(total_loss, detached_stats)` where `detached_stats` holds `pref_loss`, `margin`,
    `accuracy`, `chosen_nll`, and `rejected_nll`.
    """
    valid = (c_cnt > 0) & (r_cnt > 0)
    if not bool(valid.any()):
        zero = c_sum.new_zeros((), dtype=torch.float32)
        return zero, {k: zero.detach() for k in ("pref_loss", "margin", "accuracy", "chosen_nll", "rejected_nll")}

    cs, cc = c_sum[valid], c_cnt[valid]
    rs, rc = r_sum[valid], r_cnt[valid]
    c_mean = cs / cc
    r_mean = rs / rc
    chosen_nll = (-c_mean).mean()
    rejected_nll = (-r_mean).mean()

    if loss_type == "simpo":
        rw = beta * c_mean
        rl = beta * r_mean
        margin = rw - rl
        pref = -F.logsigmoid(margin - gamma).mean()
    elif loss_type == "dpo":
        if ref_c_sum is None or ref_r_sum is None:
            raise ValueError("DPO requires ref_c_sum and ref_r_sum from the frozen reference model")
        rw = beta * (cs - ref_c_sum[valid])
        rl = beta * (rs - ref_r_sum[valid])
        margin = rw - rl
        pref = -F.logsigmoid(margin).mean()
    elif loss_type == "apo_zero":
        if ref_c_sum is None or ref_r_sum is None:
            raise ValueError("APO-zero requires ref_c_sum and ref_r_sum from the frozen reference model")
        rw = beta * (cs - ref_c_sum[valid])
        rl = beta * (rs - ref_r_sum[valid])
        margin = rw - rl
        # Shifted by +1 vs (-sigmoid(rw) + sigmoid(rl)): identical gradient, strictly positive in (0, 2).
        pref = (torch.sigmoid(-rw) + torch.sigmoid(rl)).mean()
    else:
        raise ValueError(f"unknown align_loss {loss_type!r}: expected one of {ALIGN_LOSSES}")

    total = pref + nll_weight * chosen_nll if nll_weight > 0 else pref
    stats = {
        "pref_loss": pref.detach(),
        "margin": margin.mean().detach(),
        "accuracy": (margin > 0).float().mean().detach(),
        "chosen_nll": chosen_nll.detach(),
        "rejected_nll": rejected_nll.detach(),
    }
    return total, stats


# ---- accumulation, evaluation and training loop -----------------------------------------------


def _wants_compile(cfg: AlignConfig, device: torch.device) -> bool:
    return cfg.compile if cfg.compile is not None else device.type == "cuda"


def _prep_side(
    ids: torch.Tensor,
    mask: torch.Tensor,
    pair_ids: torch.Tensor,
    isolate_docs: bool,
    device: torch.device,
    mark_dynamic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    cu = cu_seqlens_from_doc_ids(pair_ids) if isolate_docs else None
    ids_dev = _to_device(ids, device)
    mask_dev = _to_device(mask, device)
    pids_dev = _to_device(pair_ids, device)
    cu_dev = _to_device(cu, device)
    if mark_dynamic and cu_dev is not None and cu_dev.shape[0] >= 2:
        from torch import _dynamo

        _dynamo.mark_dynamic(cu_dev, 0)
    return ids_dev, mask_dev, pids_dev, cu_dev


def accumulate_align_gradients(
    model: FishGPT,
    ref_model: FishGPT | None,
    batches: list[PrefBatch],
    cfg: AlignConfig,
    device: torch.device,
    trunk_fn=None,
) -> tuple[dict[str, float], int, dict]:
    """Forward and backward across one step's paired micro-batches, weighted by valid pair count."""
    counts = [valid_pair_count(b) for b in batches]
    total_pairs = sum(counts)
    if total_pairs == 0:
        zeros = {k: 0.0 for k in ("loss", "pref_loss", "margin", "accuracy", "chosen_nll", "rejected_nll")}
        return zeros, 0, {}

    accum = {k: torch.zeros((), device=device) for k in ("loss", "pref_loss", "margin", "accuracy", "chosen_nll", "rejected_nll")}
    moe_agg: dict = {}
    mark_dyn = trunk_fn is not None

    for b, k in zip(batches, counts):
        if k == 0:
            continue
        w = k / total_pairs
        c_ids, c_mask, c_pids, c_cu = _prep_side(b.c_ids, b.c_mask, b.c_pair_ids, cfg.isolate_docs, device, mark_dyn)
        r_ids, r_mask, r_pids, r_cu = _prep_side(b.r_ids, b.r_mask, b.r_pair_ids, cfg.isolate_docs, device, mark_dyn)

        ref_c_sum = ref_r_sum = None
        if ref_model is not None:
            with torch.no_grad(), autocast(device):
                ref_c_sum, _, _ = sequence_logprobs(
                    ref_model, c_ids, c_mask, c_pids, b.n_pairs,
                    isolate_docs=cfg.isolate_docs, cu_seqlens=c_cu,
                )
                ref_r_sum, _, _ = sequence_logprobs(
                    ref_model, r_ids, r_mask, r_pids, b.n_pairs,
                    isolate_docs=cfg.isolate_docs, cu_seqlens=r_cu,
                )

        with autocast(device):
            c_sum, c_cnt, c_moe = sequence_logprobs(
                model, c_ids, c_mask, c_pids, b.n_pairs,
                isolate_docs=cfg.isolate_docs, cu_seqlens=c_cu, trunk_fn=trunk_fn,
            )
            r_sum, r_cnt, r_moe = sequence_logprobs(
                model, r_ids, r_mask, r_pids, b.n_pairs,
                isolate_docs=cfg.isolate_docs, cu_seqlens=r_cu, trunk_fn=trunk_fn,
            )
            loss, stats = preference_loss(
                c_sum, c_cnt, r_sum, r_cnt,
                loss_type=cfg.align_loss,
                beta=cfg.beta,
                gamma=cfg.gamma,
                nll_weight=cfg.nll_weight,
                ref_c_sum=ref_c_sum,
                ref_r_sum=ref_r_sum,
            )
            backward_loss = loss
            if c_moe or r_moe:
                aux = (c_moe.get("aux_loss", 0.0) + r_moe.get("aux_loss", 0.0)) * 0.5
                backward_loss = backward_loss + aux

        (backward_loss * w).backward()

        accum["loss"] = accum["loss"] + loss.detach().float() * w
        for name, val in stats.items():
            accum[name] = accum[name] + val.float() * w

        if "balance" in c_moe and "balance" in r_moe:
            bal = 0.5 * (c_moe["balance"].float() + r_moe["balance"].float()) * w
            moe_agg["balance"] = moe_agg["balance"] + bal if "balance" in moe_agg else bal
            cnts = c_moe["expert_counts"] + r_moe["expert_counts"]
            moe_agg["expert_counts"] = moe_agg["expert_counts"] + cnts if "expert_counts" in moe_agg else cnts
        if "z_loss" in c_moe and "z_loss" in r_moe:
            zl = 0.5 * (c_moe["z_loss"].float() + r_moe["z_loss"].float()) * w
            moe_agg["z_loss"] = moe_agg["z_loss"] + zl if "z_loss" in moe_agg else zl

    return {k: v.item() for k, v in accum.items()}, total_pairs, moe_agg


@torch.no_grad()
def evaluate_align(
    model: FishGPT,
    ref_model: FishGPT | None,
    batches: list[PrefBatch],
    cfg: AlignConfig,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate alignment loss, margin, pairwise accuracy, and chosen/rejected NLL on held-out pairs."""
    model.eval()
    totals = {k: 0.0 for k in ("loss", "pref_loss", "margin", "accuracy", "chosen_nll", "rejected_nll")}
    total_pairs = 0
    for b in batches:
        k = valid_pair_count(b)
        if k == 0:
            continue
        c_ids, c_mask, c_pids, c_cu = _prep_side(b.c_ids, b.c_mask, b.c_pair_ids, cfg.isolate_docs, device, False)
        r_ids, r_mask, r_pids, r_cu = _prep_side(b.r_ids, b.r_mask, b.r_pair_ids, cfg.isolate_docs, device, False)
        with autocast(device):
            ref_c_sum = ref_r_sum = None
            if ref_model is not None:
                ref_c_sum, _, _ = sequence_logprobs(
                    ref_model, c_ids, c_mask, c_pids, b.n_pairs,
                    isolate_docs=cfg.isolate_docs, cu_seqlens=c_cu,
                )
                ref_r_sum, _, _ = sequence_logprobs(
                    ref_model, r_ids, r_mask, r_pids, b.n_pairs,
                    isolate_docs=cfg.isolate_docs, cu_seqlens=r_cu,
                )
            c_sum, c_cnt, _ = sequence_logprobs(
                model, c_ids, c_mask, c_pids, b.n_pairs,
                isolate_docs=cfg.isolate_docs, cu_seqlens=c_cu,
            )
            r_sum, r_cnt, _ = sequence_logprobs(
                model, r_ids, r_mask, r_pids, b.n_pairs,
                isolate_docs=cfg.isolate_docs, cu_seqlens=r_cu,
            )
            loss, stats = preference_loss(
                c_sum, c_cnt, r_sum, r_cnt,
                loss_type=cfg.align_loss,
                beta=cfg.beta,
                gamma=cfg.gamma,
                nll_weight=cfg.nll_weight,
                ref_c_sum=ref_c_sum,
                ref_r_sum=ref_r_sum,
            )
        totals["loss"] += loss.item() * k
        for name, val in stats.items():
            totals[name] += val.item() * k
        total_pairs += k
    model.train()
    denom = max(total_pairs, 1)
    return {k: v / denom for k, v in totals.items()}


def _check_align_same(cfg: AlignConfig, model: FishGPT, state: dict) -> None:
    saved = state["train_config"]
    changed = [
        f"{name} ({saved.get(name)!r} -> {getattr(cfg, name)!r})"
        for name in ALIGN_FIXED
        if saved.get(name) != getattr(cfg, name)
    ]
    if saved_config(state["model_config"]) != asdict(model.config):
        changed.append("the model's size or shape")
    if changed:
        raise ValueError(
            "the checkpoint was made with different settings: " + ", ".join(changed)
            + ". Use the original settings, or a new output folder for a new run"
        )


def align_train(
    cfg: AlignConfig,
    model: FishGPT,
    ref_model: FishGPT | None,
    stream: PrefStream,
    eval_batches: list[PrefBatch],
    checkpoints: Checkpoints,
    out: Path,
    device: torch.device,
    samples: Callable | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Run Stage 4 alignment training with full checkpointing, mirroring, evals, and resume."""
    if cfg.needs_ref and ref_model is None:
        raise ValueError(f"align_loss={cfg.align_loss!r} requires a frozen reference model")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metrics, chart = out / "metrics.jsonl", out / "loss.png"

    total_steps = (cfg.tokens if cfg.tokens is not None else int(cfg.epochs * stream.tokens_per_epoch)) // cfg.batch_tokens
    if total_steps < 2:
        what = f"{cfg.tokens:,} tokens" if cfg.tokens is not None else f"{cfg.epochs} epochs of {stream.tokens_per_epoch:,} tokens"
        raise ValueError(f"{what} is under 2 steps of {cfg.batch_tokens:,}")
    decay_steps = max(1, round(cfg.decay_fraction * total_steps))
    if cfg.lr_schedule == "constant":
        warmup_steps = min(cfg.warmup_steps, total_steps)
    elif cfg.lr_schedule == "decay":
        warmup_steps = min(cfg.warmup_steps, total_steps - 1)
    else:
        warmup_steps = min(cfg.warmup_steps, total_steps - decay_steps)

    model.to(device).train()
    if ref_model is not None:
        ref_model.to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizers = build_optimizers(model, cfg.lr, cfg.weight_decay)
    schedulers = build_schedulers(optimizers, total_steps, warmup_steps, decay_steps, schedule=cfg.lr_schedule)
    step, tokens, pairs_seen, elapsed_before, resumed_at = 0, 0, 0, 0.0, None

    state = checkpoints.load_latest()
    if state is not None:
        _check_align_same(cfg, model, state)
        model.load_state_dict(state["model"])
        for opt, s in zip(optimizers, state["optimizers"]):
            opt.load_state_dict(s)
        for sched, s in zip(schedulers, state["schedulers"]):
            sched.load_state_dict(s)
        stream.load_state_dict(state["loader"])
        torch.set_rng_state(state["rng"]["torch"])
        if torch.cuda.is_available() and state["rng"]["cuda"]:
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        step, tokens = state["step"], state["tokens"]
        pairs_seen = state.get("pairs", 0)
        elapsed_before, resumed_at = state["elapsed"], state["step"]
        log(f"resumed at step {step:,} of {total_steps:,} ({pairs_seen:,} pairs, {tokens / 1e6:.1f}M tok/side so far)")
        if state.get("git_commit") != _git_commit():
            log(f"  note: the code has changed since that checkpoint ({state.get('git_commit')} -> {_git_commit()})")
    else:
        groups = split_parameters(model)
        obj_desc = (
            f"SimPO (beta={cfg.beta:g}, gamma={cfg.gamma:g}, nll={cfg.nll_weight:g}, ref-free)"
            if cfg.align_loss == "simpo"
            else f"{cfg.align_loss.upper()} (beta={cfg.beta:g}, nll={cfg.nll_weight:g}, frozen ref)"
        )
        log(
            f"starting align [{obj_desc}]: {total_steps:,} steps of {cfg.batch_tokens:,} tok/side "
            f"({cfg.accumulation} x {cfg.micro_batch} x {cfg.seq_len} x 2 sides); "
            f"Muon {sum(p.numel() for p in groups['muon']) / 1e6:.1f}M, AdamW "
            f"{sum(p.numel() for g in ('adamw_decay', 'adamw_no_decay') for p in groups[g]) / 1e6:.1f}M"
            + (f", BatchedMuon {sum(p.numel() for p in groups['muon_batched']) / 1e6:.1f}M"
               if groups["muon_batched"] else "")
        )

    trunk_fn = None
    if _wants_compile(cfg, device):
        from torch import _dynamo

        _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 128)
        if hasattr(_dynamo.config, "accumulated_cache_size_limit"):
            _dynamo.config.accumulated_cache_size_limit = max(
                _dynamo.config.accumulated_cache_size_limit, 1024
            )
        if model.config.num_experts > 0:
            def _run_trunk(ids, doc_ids, cu):
                return _forward_trunk_moe(model, ids, doc_ids, cu)
        else:
            def _run_trunk(ids, doc_ids, cu):
                return _forward_trunk_dense(model, ids, doc_ids, cu)
        trunk_fn = torch.compile(_run_trunk)
        log("compiling the policy trunk: the first step takes a minute or two longer")

    session_start = last_save = window_start = time.monotonic()
    window_tokens, window_pairs, eval_loss = 0, 0, None
    window_counts = None
    loader_state = stream.state_dict()

    def elapsed() -> float:
        return elapsed_before + time.monotonic() - session_start

    drawing, last_drawn = True, -math.inf

    def draw() -> None:
        nonlocal drawing, last_drawn
        if drawing:
            try:
                plot_run(metrics, chart)
                last_drawn = time.monotonic()
            except Exception as e:  # noqa: BLE001
                drawing = False
                log(f"  couldn't draw {chart.name} ({type(e).__name__}: {e}); training carries on without it")

    def record(entry: dict) -> None:
        with open(metrics, "a") as f:
            f.write(json.dumps(entry) + "\n")
        if "eval_loss" in entry or time.monotonic() - last_drawn >= 60:
            draw()

    def save(extra: tuple[Path, ...] = ()) -> None:
        nonlocal last_save
        snapshot = {
            "step": step, "tokens": tokens, "pairs": pairs_seen, "elapsed": elapsed(),
            "model": model.state_dict(),
            "optimizers": [opt.state_dict() for opt in optimizers],
            "schedulers": [sched.state_dict() for sched in schedulers],
            "loader": loader_state,
            "rng": {"torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
            "train_config": asdict(cfg), "model_config": asdict(model.config), "git_commit": _git_commit(),
        }
        draw()
        path = checkpoints.save(snapshot, step, extra_files=[metrics, *([chart] if chart.exists() else []), *extra])
        last_save = time.monotonic()
        log(f"  saved {path.name}")

    try:
        while True:
            if (step % cfg.eval_every == 0 and step != resumed_at) or step == total_steps:
                ev = evaluate_align(model, ref_model, eval_batches, cfg, device)
                eval_loss = ev["loss"]
                record({
                    "step": step, "tokens": tokens, "pairs": pairs_seen,
                    "eval_loss": eval_loss,
                    "eval_pref_loss": ev["pref_loss"],
                    "eval_margin": ev["margin"],
                    "eval_accuracy": ev["accuracy"],
                    "eval_chosen_nll": ev["chosen_nll"],
                    "eval_rejected_nll": ev["rejected_nll"],
                    "minutes": elapsed() / 60,
                })
                log(
                    f"step {step:,}: eval loss {eval_loss:.4f} | margin {ev['margin']:.3f} | "
                    f"acc {ev['accuracy']:.1%} | chosen nll {ev['chosen_nll']:.3f}"
                )
                if samples is not None:
                    for text in samples(model):
                        log(f"    {text!r}")
            if step >= total_steps:
                break
            at_step = cfg.stop_at_step is not None and step >= cfg.stop_at_step
            if at_step or (cfg.max_minutes is not None and (time.monotonic() - session_start) / 60 >= cfg.max_minutes):
                save()
                checkpoints.wait(final=True)
                how = "without --stop-at-step (or with a later one)" if at_step else "the same command again"
                log(f"paused at step {step:,} of {total_steps:,}; to continue, run {how}")
                return {"status": "paused", "step": step, "eval_loss": eval_loss}

            batches = [stream.next_batch() for _ in range(cfg.accumulation)]
            stats, step_pairs, moe = accumulate_align_gradients(model, ref_model, batches, cfg, device, trunk_fn)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
            loss = stats["loss"]
            if moe:
                window_counts = moe["expert_counts"] if window_counts is None else window_counts + moe["expert_counts"]
            for name, value in (("loss", loss), ("gradient", grad_norm)):
                if not math.isfinite(value):
                    raise FloatingPointError(
                        f"the {name} became {value} at step {step}, before the weights changed; "
                        "the last checkpoint is unaffected"
                    )
            with _whole():
                for opt in optimizers:
                    opt.step()
                for sched in schedulers:
                    sched.step()
                model.zero_grad(set_to_none=True)
                step += 1
                tokens += cfg.batch_tokens
                pairs_seen += step_pairs
                window_tokens += cfg.batch_tokens
                window_pairs += step_pairs
                loader_state = stream.state_dict()

            if step % cfg.log_every == 0 or step == total_steps:
                now = time.monotonic()
                dt = max(now - window_start, 1e-9)
                per_second = window_tokens / dt
                pairs_per_s = window_pairs / dt
                left = (total_steps - step) * cfg.batch_tokens / per_second / 3600
                lr = optimizers[0].param_groups[0]["lr"]
                entry = {
                    "step": step, "tokens": tokens, "pairs": pairs_seen,
                    "loss": loss, "pref_loss": stats["pref_loss"], "margin": stats["margin"],
                    "accuracy": stats["accuracy"], "chosen_nll": stats["chosen_nll"],
                    "rejected_nll": stats["rejected_nll"], "lr": lr, "grad_norm": grad_norm,
                    "tokens_per_s": per_second, "pairs_per_s": pairs_per_s, "minutes": elapsed() / 60,
                }
                if device.type == "cuda":
                    entry["memory_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
                if moe:
                    entry["balance_loss"] = float(moe["balance"])
                    if "z_loss" in moe:
                        entry["z_loss"] = float(moe["z_loss"])
                    shares = expert_shares(window_counts)
                    if shares is not None:
                        entry["expert_min_share"], entry["expert_max_share"] = shares
                    window_counts = None
                record(entry)
                log(
                    f"step {step:,}/{total_steps:,} | loss {loss:.4f} | margin {stats['margin']:.3f} | "
                    f"acc {stats['accuracy']:.1%} | nll {stats['chosen_nll']:.3f} | lr {lr:.2e} | "
                    f"grad {grad_norm:.2f} | {pairs_per_s:,.1f} pairs/s | {elapsed() / 60:.1f} min, ~{left:.1f} h left"
                )
                window_start, window_tokens, window_pairs = now, 0, 0
            if time.monotonic() - last_save >= cfg.save_every_minutes * 60:
                save()
    except KeyboardInterrupt:
        log(f"interrupted: saving a checkpoint at step {step:,}, please wait (stopping again would lose it)")
        model.zero_grad(set_to_none=True)
        save()
        checkpoints.wait(final=True)
        log(f"interrupted at step {step:,}; run the same command again to continue")
        return {"status": "interrupted", "step": step, "eval_loss": eval_loss}

    final = out / "final.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": asdict(model.config), "train_config": asdict(cfg),
         "step": step, "eval_loss": eval_loss},
        final,
    )
    save(extra=(final,))
    checkpoints.wait(final=True)
    log(f"done: {step:,} steps, eval loss {eval_loss:.4f}; weights in {final}")
    return {"status": "done", "step": step, "eval_loss": eval_loss}
