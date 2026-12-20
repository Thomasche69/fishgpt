"""The mixture-of-experts feed-forward block, as in Qwen3.5-MoE.

    x -> router scores -> softmax over all experts (fp32) -> top k, renormalised to sum to 1
      -> the k chosen experts (SwiGLUs, their weights stacked in 3-D tensors), weighted, summed
      + the shared expert (a SwiGLU every token uses), scaled by sigmoid(shared_expert_gate(x))

Parameter names, weight layout and maths copy transformers 5.24.1's Qwen3_5MoeSparseMoeBlock,
so weights copy across one-to-one. The routed experts run one of two ways, with the same result:

    loop      one matmul per expert that got tokens, like transformers' eager code. Finding
              those experts reads indices back to the host. CPU, Apple GPU, older NVIDIA GPUs
              (before compute capability 8.0, such as the T4), tests, chat.
    grouped   sort the token copies by expert, then two grouped_mm calls cover every expert
              at once. No host round-trips, so torch.compile keeps one graph. CUDA from
              compute capability 8.0 (A100, L4, H100), in bf16.

The balancing loss is Switch Transformer's, per layer: transformers' load_balancing_loss_func
applied to one layer's router scores at a time, then averaged over the layers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FishConfig
from .layers import SwiGLU, _upcast


def route(router_logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's top_k experts: softmax over all experts in fp32 (fp64 stays fp64), top-k,
    and the k weights renormalised to sum to 1. Returns weights (T, k) in the logits' dtype and
    indices (T, k) int64."""
    probs = _upcast(router_logits).softmax(dim=-1)
    weights, indices = probs.topk(top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(router_logits.dtype), indices


def experts_loop(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, gate_up_proj: torch.Tensor,
                 down_proj: torch.Tensor) -> torch.Tensor:
    """The routed experts one at a time, as transformers' eager code runs them. x (T, d) -> (T, d)."""
    out = torch.zeros_like(x)
    for e in indices.unique().tolist():
        pos, tok = torch.where(indices.T == e)  # (k, T) as in transformers, so rows come in its order
        gate, up = F.linear(x[tok], gate_up_proj[e]).chunk(2, dim=-1)
        y = F.linear(F.silu(gate) * up, down_proj[e])
        out.index_add_(0, tok, (y * weights[tok, pos, None]).to(out.dtype))
    return out


def experts_grouped(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, gate_up_proj: torch.Tensor,
                    down_proj: torch.Tensor, mm=None) -> torch.Tensor:
    """The routed experts all at once, without host syncs; the same result as experts_loop.

    `mm(a, b, offs=...)` is called like F.grouped_mm: rows offs[e-1]:offs[e] of a (N, K) are
    multiplied by b[e] (K, M). It defaults to F.grouped_mm, looked up here rather than at import:
    it arrived in torch 2.10, and older versions must still import this module. On CUDA the
    operands go to bf16, which grouped_mm needs; the casts are differentiable, so the gradients
    come back in the dtypes of x and the weights. The output is in x's dtype.
    """
    if mm is None:
        mm = F.grouped_mm
    num_experts, k = gate_up_proj.shape[0], indices.shape[1]
    experts, order = indices.reshape(-1).sort(stable=True)  # copy i is token i // k's choice i % k
    token = order // k
    # Each expert's end row among the sorted copies: bincount(experts, minlength=E).cumsum(0), but
    # without bincount, whose output length depends on the data (on CUDA it reads max() back to the host).
    offs = torch.searchsorted(experts, torch.arange(num_experts, device=experts.device), right=True)
    offs = offs.to(torch.int32)
    rows, gate_up, down = x[token], gate_up_proj, down_proj
    if x.is_cuda:
        rows, gate_up, down = rows.to(torch.bfloat16), gate_up.to(torch.bfloat16), down.to(torch.bfloat16)
    gate, up = mm(rows, gate_up.transpose(-2, -1), offs=offs).chunk(2, dim=-1)
    y = mm(F.silu(gate) * up, down.transpose(-2, -1), offs=offs)
    out = torch.zeros_like(x)
    out.index_add_(0, token, (y * weights.reshape(-1)[order, None]).to(out.dtype))
    return out


@torch.compiler.assume_constant_result
def _gpu_has_grouped_mm(index: int | None) -> bool:
    """Whether CUDA device `index` (None: the current one) has compute capability 8.0 or later.
    torch.compile takes the answer as a constant instead of tracing into the query."""
    return torch.cuda.get_device_capability(index) >= (8, 0)


def use_grouped(device: torch.device) -> bool:
    """Whether "auto" runs the grouped path here: the installed torch has F.grouped_mm (2.10 or
    later), and the device is a CUDA GPU that grouped_mm supports, compute capability 8.0 or later
    (A100, L4, H100). Anything else, like Colab's T4 (7.5), takes the loop."""
    return device.type == "cuda" and hasattr(F, "grouped_mm") and _gpu_has_grouped_mm(device.index)


def reference_grouped_mm(a: torch.Tensor, b: torch.Tensor, *, offs: torch.Tensor) -> torch.Tensor:
    """What grouped_mm computes, in plain PyTorch with no host syncs: row n of a times b[e], where
    offs[e-1] <= n < offs[e]. Every expert multiplies every row and keeps only its own, so it does
    E times the work; for tests and GPU check 8, not training."""
    rows = torch.arange(a.shape[0], device=a.device, dtype=offs.dtype)
    group = torch.searchsorted(offs, rows, right=True)  # each row's expert
    out = a.new_zeros(a.shape[0], b.shape[-1])
    for e in range(b.shape[0]):
        out = out + torch.where((group == e)[:, None], a @ b[e], 0)
    return out


class Router(nn.Module):
    """One score per expert: x @ weight.T. A plain weight, not an nn.Linear (as in transformers),
    so the optimizer split treats it as a gating matrix rather than a hidden layer."""

    def __init__(self, num_experts: int, hidden_size: int, std: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))
        nn.init.normal_(self.weight, mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class Experts(nn.Module):
    """The routed experts' weights, stacked: expert e computes down_e(silu(gate_e(x)) * up_e(x)),
    where gate_e and up_e are the first and second halves of gate_up_proj[e]."""

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int, std: float):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size, hidden_size))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        nn.init.normal_(self.gate_up_proj, mean=0.0, std=std)
        nn.init.normal_(self.down_proj, mean=0.0, std=std)


class SparseMoeBlock(nn.Module):
    """The feed-forward block of an MoE layer. `implementation` picks how the routed experts run:
    "grouped", "loop", or "auto" (grouped on a GPU that grouped_mm supports, see use_grouped;
    otherwise the loop)."""

    def __init__(self, config: FishConfig, implementation: str = "auto"):
        super().__init__()
        d, std = config.hidden_size, config.initializer_range
        self.top_k = config.num_experts_per_tok
        self.implementation = implementation
        self.gate = Router(config.num_experts, d, std)
        self.experts = Experts(config.num_experts, d, config.moe_intermediate_size, std)
        self.shared_expert = SwiGLU(d, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(d, 1, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, T, d) -> the output (B, T, d) and the router scores (B*T, E)."""
        if self.implementation not in ("auto", "grouped", "loop"):
            raise ValueError(f"unknown MoE implementation {self.implementation!r}: auto, grouped or loop")
        grouped = self.implementation == "grouped" or (self.implementation == "auto" and use_grouped(x.device))
        batch, time, d = x.shape
        flat = x.reshape(-1, d)
        router_logits = self.gate(flat)
        weights, indices = route(router_logits, self.top_k)
        experts = experts_grouped if grouped else experts_loop
        routed = experts(flat, indices, weights, self.experts.gate_up_proj, self.experts.down_proj)
        shared = torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        return (routed + shared).reshape(batch, time, d), router_logits


def _counts(indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    """How many token copies each expert got, int64 (E,). Fixed size, so no host sync."""
    flat = indices.reshape(-1)
    return torch.zeros(num_experts, dtype=torch.int64, device=flat.device).scatter_add_(0, flat, torch.ones_like(flat))


def balance_loss(router_logits: list[torch.Tensor], top_k: int) -> torch.Tensor:
    """Switch Transformer's balancing loss for each layer, then the mean over layers.

    A layer's loss is E x sum over experts of (that layer's token copies sent to the expert, per
    token) x (its mean router probability): transformers' load_balancing_loss_func on that layer
    alone. Given all layers at once, that function pools an expert number's load across layers.
    """
    losses = []
    for logits in router_logits:
        rows, num_experts = logits.shape
        probs = _upcast(logits).softmax(dim=-1)
        indices = probs.topk(top_k, dim=-1).indices
        tokens_per_expert = _counts(indices, num_experts).to(probs.dtype) / rows
        prob_per_expert = probs.sum(dim=0) / rows
        losses.append((tokens_per_expert * prob_per_expert).sum() * num_experts)
    return torch.stack(losses).mean()


def router_z_loss(router_logits: list[torch.Tensor]) -> torch.Tensor:
    """ST-MoE / OLMoE router z-loss: mean squared logsumexp of router logits across all layers.
    Keeps bf16 router logits bounded so softmax never saturates or spikes."""
    losses = [torch.logsumexp(_upcast(logits), dim=-1).square().mean() for logits in router_logits]
    return torch.stack(losses).mean()


def expert_counts(router_logits: list[torch.Tensor], top_k: int) -> torch.Tensor:
    """(layers, E) int64, detached: how many token copies each layer's experts got."""
    return torch.stack([_counts(route(logits.detach(), top_k)[1], logits.shape[-1]) for logits in router_logits])
