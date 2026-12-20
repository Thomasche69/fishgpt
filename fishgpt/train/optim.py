"""Optimizers and the learning-rate schedule for training fishgpt.

Muon (PyTorch's own, torch >= 2.9) trains the hidden weight matrices, and AdamW trains the
rest. Muon uses Moonlight's scaling ("match_rms_adamw"): every Muon update has the same size
as a typical AdamW update, so both optimizers share one learning rate and one weight decay.

    Muon, weight decay      every nn.Linear weight in the decoder layers and the MTP head,
                            except each DeltaNet layer's two per-head gate projections
    BatchedMuon, weight     the MoE experts' stacked 3-D weights (gate_up_proj and down_proj),
    decay                   one matrix per expert (gate_up_proj: two, gate and up)
    AdamW, weight decay     the token embedding (also the output layer), an untied output
                            layer, the DeltaNet gate projections in_proj_a and in_proj_b,
                            the short conv1d weights, the MoE router, and each MoE block's
                            shared_expert_gate (a Linear, but a single row: Muon is for
                            hidden matrices)
    AdamW, no weight decay  every 1-D parameter: norm scales, A_log and dt_bias. Decaying
                            these would pull GatedRMSNorm's scale toward 0 and shift how fast
                            DeltaNet's memory forgets.

Both weight decays are decoupled: each step multiplies a weight by (1 - lr * weight_decay).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..layers import GatedDeltaNet
from ..moe import SparseMoeBlock
from .batched_muon import BatchedMuon


def split_parameters(model: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Sort the trainable parameters into the groups described above.

    "muon_batched" is empty for a dense model. Within it, gate_up_proj parameters come first and
    down_proj parameters second, in layer order (build_optimizers gives them different "chunks").
    """
    linear = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}
    not_muon = {id(p) for m in model.modules() if isinstance(m, GatedDeltaNet)
                for p in (m.in_proj_a.weight, m.in_proj_b.weight)}
    blocks = [m for m in model.modules() if isinstance(m, SparseMoeBlock)]
    not_muon.update(id(m.shared_expert_gate.weight) for m in blocks)
    head = getattr(model, "lm_head", None)
    if head is not None:
        not_muon.add(id(head.weight))
    groups: dict[str, list[nn.Parameter]] = {"muon": [], "adamw_decay": [], "adamw_no_decay": [],
                                             "muon_batched": []}
    gate_up = [m.experts.gate_up_proj for m in blocks]
    down = [m.experts.down_proj for m in blocks]
    batched = {id(p) for p in gate_up + down}
    groups["muon_batched"] = [p for p in gate_up + down if p.requires_grad]
    for p in model.parameters():
        if not p.requires_grad or id(p) in batched:
            continue
        if p.ndim < 2:
            groups["adamw_no_decay"].append(p)
        elif id(p) in linear and id(p) not in not_muon:
            groups["muon"].append(p)
        else:
            groups["adamw_decay"].append(p)
    return groups


def build_optimizers(model: nn.Module, lr: float, weight_decay: float = 0.1,
                     betas: tuple[float, float] = (0.9, 0.95), momentum: float = 0.95) -> list[torch.optim.Optimizer]:
    """[Muon, AdamW] (plus a BatchedMuon for an MoE model), sharing one learning rate and one weight
    decay. Step every optimizer in the list at every update."""
    groups = split_parameters(model)
    muon = torch.optim.Muon(groups["muon"], lr=lr, weight_decay=weight_decay, momentum=momentum,
                            nesterov=True, adjust_lr_fn="match_rms_adamw")
    adamw = torch.optim.AdamW(
        [{"params": groups["adamw_decay"], "weight_decay": weight_decay},
         {"params": groups["adamw_no_decay"], "weight_decay": 0.0}],
        lr=lr, betas=betas, eps=1e-8,
    )
    optimizers = [muon, adamw]
    if groups["muon_batched"]:
        # gate_up_proj (E, 2f, d) is a gate and an up matrix per expert; down_proj (E, d, f) is one.
        n = len(groups["muon_batched"]) // 2
        optimizers.append(BatchedMuon(
            [{"params": groups["muon_batched"][:n], "chunks": 2},
             {"params": groups["muon_batched"][n:], "chunks": 1}],
            lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=True, adjust_lr_fn="match_rms_adamw"))
    return optimizers


def wsd(step: int, total_steps: int, warmup_steps: int, decay_steps: int) -> float:
    """Warmup-stable-decay: the learning-rate multiplier at optimizer step `step` (from 0).

    It rises linearly over `warmup_steps`, holds at 1, then falls linearly to 0 over the last
    `decay_steps`. Every length counts optimizer steps, not micro-batches: with gradient
    accumulation the two differ, and mixing them up stops the decay from ever happening.
    """
    if warmup_steps < 0 or decay_steps < 1 or warmup_steps + decay_steps > total_steps:
        raise ValueError(f"warmup {warmup_steps} and decay {decay_steps} don't fit in {total_steps} steps")
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if step >= total_steps - decay_steps:
        return max(0.0, (total_steps - step) / decay_steps)
    return 1.0


def lr_multiplier(step: int, total_steps: int, warmup_steps: int, decay_steps: int, schedule: str = "wsd") -> float:
    """Learning-rate multiplier for `wsd` (warmup-stable-decay), `constant` (Stage 1 warmup + flat
    plateau), or `decay` (Stage 2 annealing: optional short warmup then linear decay to 0)."""
    if schedule == "wsd":
        return wsd(step, total_steps, warmup_steps, decay_steps)
    if schedule == "constant":
        if warmup_steps < 0 or warmup_steps > total_steps:
            raise ValueError(f"warmup {warmup_steps} doesn't fit in {total_steps} steps")
        return (step + 1) / warmup_steps if warmup_steps > 0 and step < warmup_steps else 1.0
    if schedule == "decay":
        if warmup_steps < 0 or warmup_steps >= total_steps:
            raise ValueError(f"warmup {warmup_steps} leaves no decay steps in {total_steps} steps")
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        rem = total_steps - warmup_steps
        return max(0.0, (total_steps - step) / rem)
    raise ValueError(f"unknown lr_schedule {schedule!r}: expected wsd, constant or decay")


def build_schedulers(
    optimizers: list[torch.optim.Optimizer],
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    schedule: str = "wsd",
) -> list[torch.optim.lr_scheduler.LambdaLR]:
    """One scheduler per optimizer. Call each one's step() once after every optimizer step."""
    lr_multiplier(0, total_steps, warmup_steps, decay_steps, schedule)  # validate now, not at step 0
    return [
        torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_multiplier(step, total_steps, warmup_steps, decay_steps, schedule))
        for opt in optimizers
    ]
