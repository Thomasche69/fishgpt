"""The training loop: Muon + AdamW, bf16 on CUDA, gradient accumulation, evaluation, checkpoints.

One optimizer step uses `batch_tokens` tokens: `accumulation` micro-batches of
micro_batch x seq_len, each run forward and backward before the step. A step's loss is the
mean over every target token in the step, so a micro-batch with more trained-on tokens (in the
chat stage) counts for more, exactly as if the whole step had been one batch.

The loop can stop at any step and carry on later with the same result: from a time budget
(max_minutes), a chosen step (stop_at_step), an interrupt, or a machine that disappeared (the
last checkpoint). Starting `train` again with the same settings resumes from the newest
checkpoint. Settings that would change the result (FIXED) must match; the rest may change.
"""

from __future__ import annotations

import json
import math
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from ..config import saved_config
from ..model import cu_seqlens_from_doc_ids
from .checkpoint import Checkpoints
from .optim import build_optimizers, build_schedulers, split_parameters
from .plot import plot_run


@dataclass
class TrainConfig:
    stage: str = "pretrain"          # "pretrain" or "chat"
    seq_len: int = 2048
    micro_batch: int = 8             # rows per forward/backward pass: 8 is fastest for fish_s on an L4 (10 GB compiled)
    batch_tokens: int = 2**19        # tokens per optimizer step (about 0.5M)
    epochs: float = 1.0              # passes over the training data
    tokens: int | None = None        # train on this many tokens (rounded down to whole steps) instead of `epochs`
    lr: float = 2e-3                 # shared by Muon and AdamW (Muon's updates are scaled to match AdamW's)
    weight_decay: float = 0.1
    warmup_steps: int = 200
    decay_fraction: float = 0.2      # for lr_schedule="wsd", the last 20% of steps decay LR linearly to 0
    lr_schedule: str = "wsd"         # "wsd", "constant" (Stage 1 plateau), or "decay" (Stage 2 annealing)
    grad_clip: float = 1.0
    mtp_weight: float = 0.0          # > 0 also trains the dense-FFN multi-token-prediction head (costs ~15% more)
    isolate_docs: bool = False       # reset RoPE, attention, conv1d and DeltaNet state across packed boundaries
    prefetch_shards: int | None = None  # None: upfront for <=20 shards, sliding window of 3 for larger corpora; 0 = upfront
    eval_every: int = 250            # steps
    eval_batches: int = 32           # micro-batches of held-out data per evaluation
    log_every: int = 10              # steps
    save_every_minutes: float = 30.0
    max_minutes: float | None = None  # stop (with a checkpoint) after this long; run again to continue
    stop_at_step: int | None = None  # stop (with a checkpoint) at this step; run again to continue
    seed: int = 0
    compile: bool | None = None      # torch.compile the loss; None: only on a GPU (~1.85x faster on an L4, ~2 min to start)

    def __post_init__(self) -> None:
        if self.stage not in ("pretrain", "chat"):
            raise ValueError(f"stage must be pretrain or chat, not {self.stage!r}")
        if self.lr_schedule not in ("wsd", "constant", "decay"):
            raise ValueError(f"lr_schedule must be wsd, constant or decay, not {self.lr_schedule!r}")
        if self.batch_tokens % (self.micro_batch * self.seq_len):
            raise ValueError(f"batch_tokens {self.batch_tokens:,} isn't a whole number of micro-batches "
                             f"of {self.micro_batch} x {self.seq_len} tokens")
        if self.epochs <= 0 or not 0 < self.decay_fraction <= 1:
            raise ValueError("epochs must be > 0 and decay_fraction in (0, 1]")
        if self.tokens is not None and self.tokens < self.batch_tokens:
            raise ValueError(f"tokens {self.tokens:,} is under one step of {self.batch_tokens:,} tokens")
        if self.prefetch_shards is not None and self.prefetch_shards < 0:
            raise ValueError(f"prefetch_shards ({self.prefetch_shards}) can't be negative")

    @property
    def accumulation(self) -> int:
        return self.batch_tokens // (self.micro_batch * self.seq_len)


# Settings that change what the run computes: a resumed run must use the same ones.
FIXED = ("stage", "seq_len", "micro_batch", "batch_tokens", "epochs", "tokens", "lr", "weight_decay", "warmup_steps",
         "decay_fraction", "lr_schedule", "grad_clip", "mtp_weight", "isolate_docs", "seed")
FIXED_DEFAULTS = {"lr_schedule": "wsd", "isolate_docs": False}


def wants_compile(cfg: TrainConfig, device: torch.device) -> bool:
    return cfg.compile if cfg.compile is not None else device.type == "cuda"


def autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def _unpack_batch(batch) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    return batch[0], batch[1], None


def n_targets(ids: torch.Tensor, mask: torch.Tensor | None, doc_ids: torch.Tensor | None = None) -> int:
    """How many tokens a batch's next-token loss is averaged over."""
    keep = torch.ones_like(ids[:, 1:], dtype=torch.bool) if mask is None else mask[:, 1:].bool()
    if doc_ids is not None:
        keep = keep & (doc_ids[:, 1:] == doc_ids[:, :-1])
    return int(keep.sum())


def _to_device(t: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if t is None:
        return None
    if device.type == "cuda":
        if t.device.type == "cpu":
            t = t.pin_memory()
        return t.to(device, non_blocking=True)
    return t.to(device)


def accumulate_gradients(model, batches, mtp_weight: float, device: torch.device,
                         loss_fn=None) -> tuple[torch.Tensor, int, dict]:
    """Forward and backward over the micro-batches of one step, each weighted by its share of
    the step's target tokens. Returns the step's mean next-token loss, its token count, and for an
    MoE model {"balance": ..., "expert_counts": ..., optional "z_loss": ...}."""
    loss_fn = loss_fn or model.loss
    unpacked = [_unpack_batch(b) for b in batches]
    counts = [n_targets(ids, mask, doc_ids) for ids, mask, doc_ids in unpacked]
    total = max(sum(counts), 1)
    main = torch.zeros((), device=device)
    moe: dict = {}
    for (ids, mask, doc_ids), n in zip(unpacked, counts):
        if n == 0:
            continue
        cu = cu_seqlens_from_doc_ids(doc_ids) if doc_ids is not None else None
        mtp_cu = (
            cu_seqlens_from_doc_ids(doc_ids[:, :-1])
            if (doc_ids is not None and mtp_weight > 0 and ids.shape[1] > 2)
            else None
        )
        ids = _to_device(ids, device)
        mask = _to_device(mask, device)
        doc_dev = _to_device(doc_ids, device)
        cu_dev = _to_device(cu, device)
        mtp_cu_dev = _to_device(mtp_cu, device)
        # Mark variable-length cu_seqlens dim 0 dynamic so varying doc counts never trigger Dynamo
        # recompiles or fall back to uncompiled eager execution after step 1.
        if loss_fn is not model.loss:
            import torch._dynamo

            if cu_dev is not None and cu_dev.shape[0] >= 2:
                torch._dynamo.mark_dynamic(cu_dev, 0)
            if mtp_cu_dev is not None and mtp_cu_dev.shape[0] >= 2:
                torch._dynamo.mark_dynamic(mtp_cu_dev, 0)
        extra = {}
        if doc_dev is not None:
            extra = {"doc_ids": doc_dev, "cu_seqlens": cu_dev}
            if mtp_cu_dev is not None:
                extra["mtp_cu_seqlens"] = mtp_cu_dev
        with autocast(device):
            loss, parts = loss_fn(ids, mtp_weight=mtp_weight, loss_mask=mask, **extra)
        (loss * (n / total)).backward()
        main = main + parts["main"].float() * (n / total)
        if "balance" in parts:
            balance = parts["balance"].float() * (n / total)
            moe["balance"] = moe["balance"] + balance if "balance" in moe else balance
            moe["expert_counts"] = moe["expert_counts"] + parts["expert_counts"] if "expert_counts" in moe \
                else parts["expert_counts"]
        if "z_loss" in parts:
            z = parts["z_loss"].float() * (n / total)
            moe["z_loss"] = moe["z_loss"] + z if "z_loss" in moe else z
    return main, total, moe


def expert_shares(counts: torch.Tensor) -> tuple[float, float] | None:
    """The least and most used (layer, expert) as a multiple of an even share: 1.0 is perfectly
    balanced, 0.0 an expert nobody used. None if nothing was routed. `counts` is (layers, experts)."""
    if not counts.sum():
        return None
    shares = counts / (counts.sum(1, keepdim=True) / counts.shape[1])
    return float(shares.min()), float(shares.max())


@torch.no_grad()
def evaluate(model, batches, device: torch.device) -> float:
    """Mean next-token loss over held-out batches (marked tokens only, for chat)."""
    model.eval()
    total, count = 0.0, 0
    for batch in batches:
        ids, mask, doc_ids = _unpack_batch(batch)
        n = n_targets(ids, mask, doc_ids)
        if n == 0:
            continue
        cu = cu_seqlens_from_doc_ids(doc_ids) if doc_ids is not None else None
        extra = {"doc_ids": doc_ids.to(device), "cu_seqlens": cu.to(device)} if doc_ids is not None else {}
        with autocast(device):
            _, parts = model.loss(ids.to(device), loss_mask=None if mask is None else mask.to(device), **extra)
        total, count = total + parts["main"].item() * n, count + n
    model.train()
    return total / max(count, 1)


@contextmanager
def _whole():
    """Hold back Ctrl-C until the block is done, so an optimizer step happens entirely or not at all."""
    if threading.current_thread() is not threading.main_thread():  # only the main thread gets signals
        yield
        return
    held = []
    previous = signal.signal(signal.SIGINT, lambda *_: held.append(True))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if held:
        raise KeyboardInterrupt


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except Exception:  # noqa: BLE001 - not a git checkout
        return None


def train(cfg: TrainConfig, model, stream, eval_batches: list, checkpoints: Checkpoints, out: Path,
          device: torch.device, samples: Callable | None = None, log: Callable[[str], None] = print) -> dict:
    """Train until the end of the schedule, or until told to stop. Returns
    {"status": "done" | "paused" | "interrupted", "step": ..., "eval_loss": ...}."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metrics, chart = out / "metrics.jsonl", out / "loss.png"
    # The stream starts the next epoch when it runs out, so `tokens` may be more than one pass.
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
    optimizers = build_optimizers(model, cfg.lr, cfg.weight_decay)
    schedulers = build_schedulers(optimizers, total_steps, warmup_steps, decay_steps, schedule=cfg.lr_schedule)
    step, tokens, elapsed_before, resumed_at = 0, 0, 0.0, None

    state = checkpoints.load_latest()
    if state is not None:
        _check_same(cfg, model, state)
        model.load_state_dict(state["model"])
        for opt, s in zip(optimizers, state["optimizers"]):
            opt.load_state_dict(s)
        for sched, s in zip(schedulers, state["schedulers"]):
            sched.load_state_dict(s)
        stream.load_state_dict(state["loader"])
        torch.set_rng_state(state["rng"]["torch"])
        if torch.cuda.is_available() and state["rng"]["cuda"]:
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        step, tokens, elapsed_before, resumed_at = state["step"], state["tokens"], state["elapsed"], state["step"]
        log(f"resumed at step {step:,} of {total_steps:,} ({tokens / 1e9:.2f}B tokens so far)")
        if state.get("git_commit") != _git_commit():
            log(f"  note: the code has changed since that checkpoint ({state.get('git_commit')} -> {_git_commit()})")
    else:
        groups = split_parameters(model)
        sched_desc = (f"warmup {warmup_steps}, constant plateau" if cfg.lr_schedule == "constant" else
                      f"warmup {warmup_steps}, linear decay to 0" if cfg.lr_schedule == "decay" else
                      f"warmup {warmup_steps}, decay over the last {decay_steps}")
        log(f"starting: {total_steps:,} steps of {cfg.batch_tokens:,} tokens ({cfg.accumulation} x "
            f"{cfg.micro_batch} x {cfg.seq_len}), {sched_desc}; "
            f"Muon {sum(p.numel() for p in groups['muon']) / 1e6:.1f}M parameters, AdamW "
            f"{sum(p.numel() for g in ('adamw_decay', 'adamw_no_decay') for p in groups[g]) / 1e6:.1f}M"
            + (f", BatchedMuon {sum(p.numel() for p in groups['muon_batched']) / 1e6:.1f}M"
               if groups["muon_batched"] else ""))

    loss_fn = model.loss
    if wants_compile(cfg, device):
        import torch._dynamo

        # Allow per-layer resume frames around eager Triton/varlen/Liger kernels without hitting the default limit of 8/64.
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            torch._dynamo.config.accumulated_cache_size_limit = max(
                torch._dynamo.config.accumulated_cache_size_limit, 1024
            )
        loss_fn = torch.compile(model.loss)
        log("compiling the loss: the first step takes a minute or two longer")
    session_start = last_save = window_start = time.monotonic()
    window_tokens, eval_loss = 0, None
    window_counts = None  # expert use since the last log line, a tensor until the line is written
    loader_state = stream.state_dict()  # where the next step starts reading

    def elapsed() -> float:
        return elapsed_before + time.monotonic() - session_start

    drawing, last_drawn = True, -math.inf

    def draw() -> None:
        """Redraw the loss chart. One that can't be drawn never stops the run."""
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
            "step": step, "tokens": tokens, "elapsed": elapsed(),
            "model": model.state_dict(),
            "optimizers": [opt.state_dict() for opt in optimizers],
            "schedulers": [sched.state_dict() for sched in schedulers],
            "loader": loader_state,
            "rng": {"torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
            "train_config": asdict(cfg), "model_config": asdict(model.config), "git_commit": _git_commit(),
        }
        draw()  # so the chart that goes with the checkpoint is up to date
        path = checkpoints.save(snapshot, step, extra_files=[metrics, *([chart] if chart.exists() else []), *extra])
        last_save = time.monotonic()
        log(f"  saved {path.name}")

    try:
        while True:
            if (step % cfg.eval_every == 0 and step != resumed_at) or step == total_steps:
                eval_loss = evaluate(model, eval_batches, device)
                record({"step": step, "tokens": tokens, "eval_loss": eval_loss, "minutes": elapsed() / 60})
                log(f"step {step:,}: eval loss {eval_loss:.4f}")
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
            main, _, moe = accumulate_gradients(model, batches, cfg.mtp_weight, device, loss_fn)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
            loss = main.item()
            if moe:
                window_counts = moe["expert_counts"] if window_counts is None else window_counts + moe["expert_counts"]
            for name, value in (("loss", loss), ("gradient", grad_norm)):
                if not math.isfinite(value):
                    raise FloatingPointError(f"the {name} became {value} at step {step}, before the weights "
                                             "changed; the last checkpoint is unaffected")
            with _whole():  # an interrupt here would leave the weights a step ahead of the step count
                for opt in optimizers:
                    opt.step()
                for sched in schedulers:
                    sched.step()
                model.zero_grad(set_to_none=True)
                step, tokens, window_tokens = step + 1, tokens + cfg.batch_tokens, window_tokens + cfg.batch_tokens
                loader_state = stream.state_dict()

            if step % cfg.log_every == 0 or step == total_steps:
                now = time.monotonic()
                per_second = window_tokens / max(now - window_start, 1e-9)
                left = (total_steps - step) * cfg.batch_tokens / per_second / 3600
                lr = optimizers[0].param_groups[0]["lr"]
                entry = {"step": step, "tokens": tokens, "loss": loss, "lr": lr, "grad_norm": grad_norm,
                         "tokens_per_s": per_second, "minutes": elapsed() / 60}
                if device.type == "cuda":  # the peak so far, for every model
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
                log(f"step {step:,}/{total_steps:,} | loss {loss:.4f} | lr {lr:.2e} | grad {grad_norm:.2f} | "
                    f"{per_second:,.0f} tok/s | {tokens / 1e9:.2f}B tokens | {elapsed() / 60:.1f} min, ~{left:.1f} h left")
                window_start, window_tokens = now, 0
            if time.monotonic() - last_save >= cfg.save_every_minutes * 60:
                save()
    except KeyboardInterrupt:
        log(f"interrupted: saving a checkpoint at step {step:,}, please wait (stopping again would lose it)")
        model.zero_grad(set_to_none=True)
        save()  # step and loader_state describe the start of the step that was cut short
        checkpoints.wait(final=True)
        log(f"interrupted at step {step:,}; run the same command again to continue")
        return {"status": "interrupted", "step": step, "eval_loss": eval_loss}

    final = out / "final.pt"
    torch.save({"model": model.state_dict(), "model_config": asdict(model.config), "train_config": asdict(cfg),
                "step": step, "eval_loss": eval_loss}, final)
    save(extra=(final,))
    checkpoints.wait(final=True)
    log(f"done: {step:,} steps, eval loss {eval_loss:.4f}; weights in {final}")
    return {"status": "done", "step": step, "eval_loss": eval_loss}


def _check_same(cfg: TrainConfig, model, state: dict) -> None:
    saved = state["train_config"]
    changed = [f"{name} ({saved.get(name, FIXED_DEFAULTS.get(name))!r} -> {getattr(cfg, name)!r})"
               for name in FIXED if saved.get(name, FIXED_DEFAULTS.get(name)) != getattr(cfg, name)]
    if saved_config(state["model_config"]) != asdict(model.config):
        changed.append("the model's size or shape")
    if changed:
        raise ValueError("the checkpoint was made with different settings: " + ", ".join(changed) +
                         ". Use the original settings, or a new output folder for a new run")

