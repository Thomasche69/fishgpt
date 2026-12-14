"""Muon for stacked expert weights.

torch.optim.Muon only takes 2-D parameters, but the experts are stacked into 3-D tensors,
(E, A, B): one matrix per expert. BatchedMuon updates every matrix in the stack exactly as
torch.optim.Muon would update it alone (same order of operations, same Newton-Schulz
iteration), but runs the whole stack through batched matmuls.

A param group may set "chunks" (default 1) for a tensor that holds several matrices side by
side along its rows: gate_up_proj (E, 2f, d) holds a gate and an up matrix per expert, so it
is trained as E * 2 matrices of shape (f, d). Each one is orthogonalized, and scaled by
match_rms_adamw, on its own.
"""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer


def _zeropower_batched(grad: torch.Tensor, ns_coefficients: tuple[float, float, float], ns_steps: int,
                       eps: float) -> torch.Tensor:
    """torch.optim._muon._zeropower_via_newtonschulz on a stack (N, A, B) of matrices."""
    a, b, c = ns_coefficients
    x = grad.to(dtype=torch.bfloat16, copy=True)
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.transpose(-2, -1)
    # Each matrix is normalised by its own norm, so the spectral norm is at most 1.
    x = x / torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True).clamp(min=eps)
    for _ in range(ns_steps):
        gram = x @ x.transpose(-2, -1)
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, gram_update, x, beta=a)
    return x.transpose(-2, -1) if tall else x


class BatchedMuon(Optimizer):
    """Muon (torch.optim.Muon's algorithm) for 3-D parameters (E, A, B), one matrix per expert."""

    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.1, momentum: float = 0.95,
                 nesterov: bool = True, ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
                 eps: float = 1e-7, ns_steps: int = 5, adjust_lr_fn: str = "match_rms_adamw"):
        if lr < 0.0 or momentum < 0.0 or weight_decay < 0.0:
            raise ValueError(f"lr, momentum and weight_decay must be >= 0, got {lr}, {momentum}, {weight_decay}")
        if adjust_lr_fn not in ("original", "match_rms_adamw", "spectral_unclamped"):
            raise ValueError(f"Adjust learning rate function {adjust_lr_fn} is not supported")
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_coefficients=ns_coefficients, eps=eps, ns_steps=ns_steps,
                        adjust_lr_fn=adjust_lr_fn, chunks=1)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 3:
                    raise ValueError(f"BatchedMuon takes 3-D parameters (E, A, B), got shape {tuple(p.shape)}")
                if p.shape[1] % group["chunks"] != 0:
                    raise ValueError(f"A parameter of shape {tuple(p.shape)} can't be split into "
                                     f"{group['chunks']} chunks along its rows")

    @staticmethod
    def _adjusted_lr(lr: float, adjust_lr_fn: str, rows: int, cols: int) -> float:
        if adjust_lr_fn == "original":
            return lr * math.sqrt(max(1, rows / cols))
        if adjust_lr_fn == "match_rms_adamw":
            return lr * 0.2 * math.sqrt(max(rows, cols))
        return lr * math.sqrt(rows / cols)  # spectral_unclamped

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, weight_decay, momentum = group["lr"], group["weight_decay"], group["momentum"]
            chunks = group["chunks"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - momentum)
                update = p.grad.lerp(buf, momentum) if group["nesterov"] else buf

                experts, rows, cols = p.shape
                # (E, chunks * A/chunks, B) -> (E * chunks, A/chunks, B): every matrix on its own.
                matrices = update.reshape(experts * chunks, rows // chunks, cols)
                ortho = _zeropower_batched(matrices, group["ns_coefficients"], group["ns_steps"], group["eps"])
                adjusted = self._adjusted_lr(lr, group["adjust_lr_fn"], rows // chunks, cols)

                p.mul_(1 - lr * weight_decay)
                p.add_(ortho.reshape(p.shape), alpha=-adjusted)
        return loss
