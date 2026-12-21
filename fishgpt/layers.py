"""The building blocks: norms, RoPE, the feed-forward, gated attention and Gated DeltaNet.

Module and weight names match Qwen's checkpoint, so loading its weights is just a matter of
stripping a prefix.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache import FishCache
from .config import FishConfig
from .kernels.gated_delta import gated_delta_rule


def _upcast(x: torch.Tensor) -> torch.Tensor:
    """At least float32: bf16/fp16 go up to fp32 (as in Qwen's code); float64 stays float64."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm whose scale is stored as (1 + weight), so weight starts at zero."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = _upcast(x)
        out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + _upcast(self.weight))).type_as(x)


class GatedRMSNorm(nn.Module):
    """DeltaNet's output norm: normalize, scale, then multiply by silu(gate)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = _upcast(x)
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight * x32.to(dtype)
        return (out * F.silu(_upcast(gate))).to(dtype)


class RotaryEmbedding(nn.Module):
    """RoPE angles for the first `rotary_dim` dimensions of each attention head."""

    def __init__(self, config: FishConfig):
        super().__init__()
        dim = config.rotary_dim
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim == 2:  # [batch, time] per-document reset positions -> [batch, 1, time, rotary_dim]
            freqs = positions.float()[..., None] * self.inv_freq[None, None, :]
            angles = torch.cat([freqs, freqs], dim=-1)[:, None]
        else:
            freqs = positions.float()[:, None] * self.inv_freq[None, :]
            angles = torch.cat([freqs, freqs], dim=-1)
        return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first cos.shape[-1] dims of x [batch, heads, time, head_dim]; pass the rest."""
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    rd = cos.shape[-1]
    x_rot, x_pass = x[..., :rd], x[..., rd:]
    half = rd // 2
    rotated = torch.cat([-x_rot[..., half:], x_rot[..., :half]], dim=-1)
    return torch.cat([x_rot * cos + rotated * sin, x_pass], dim=-1)


_VARLEN_ATTN = None
_VARLEN_SUPPORTS_GQA = False
_VARLEN_CHECKED = False


def varlen_attn_available() -> bool:
    """True when PyTorch's native varlen FlashAttention/cuDNN op is importable."""
    global _VARLEN_ATTN, _VARLEN_SUPPORTS_GQA, _VARLEN_CHECKED
    if not _VARLEN_CHECKED:
        _VARLEN_CHECKED = True
        try:
            import inspect
            from torch.nn.attention.varlen import varlen_attn

            _VARLEN_ATTN = varlen_attn
            _VARLEN_SUPPORTS_GQA = "enable_gqa" in inspect.signature(varlen_attn).parameters
        except Exception:
            _VARLEN_ATTN = None
            _VARLEN_SUPPORTS_GQA = False
    return _VARLEN_ATTN is not None


@torch.compiler.assume_constant_result
def _use_varlen(device_type: str, device_index: int | None, dtype: torch.dtype) -> bool:
    if device_type != "cuda" or dtype not in (torch.bfloat16, torch.float16) or not varlen_attn_available():
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 8


def _linear_dtype(x: torch.Tensor) -> torch.dtype:
    """Active matmul dtype for fused weight concatenation under CUDA autocast."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


@torch.compiler.disable
def _varlen_attend_packed(
    qf: torch.Tensor, kf: torch.Tensor, vf: torch.Tensor, cu_seqlens: torch.Tensor, max_len: int, scale: float
) -> torch.Tensor:
    """Packed variable-length causal FlashAttention/cuDNN on contiguous [B*T, H, D] tensors (zero transposes)."""
    h_q, h_kv = qf.shape[1], kf.shape[1]
    cu32 = cu_seqlens.to(device=qf.device, dtype=torch.int32).contiguous()
    if h_q != h_kv and not _VARLEN_SUPPORTS_GQA:
        groups = h_q // h_kv
        kf = kf.repeat_interleave(groups, dim=1).contiguous()
        vf = vf.repeat_interleave(groups, dim=1).contiguous()
    kwargs = {"scale": scale, "window_size": (-1, 0)}
    if _VARLEN_SUPPORTS_GQA:
        kwargs["enable_gqa"] = h_q != h_kv
    return _VARLEN_ATTN(qf, kf, vf, cu32, cu32, max_len, max_len, **kwargs)


def _varlen_attend(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, scale: float
) -> torch.Tensor:
    """Packed variable-length causal FlashAttention/cuDNN for [B, H, T, D] inputs."""
    batch, h_q, q_len, d = q.shape
    h_kv = k.shape[1]
    qf = q.transpose(1, 2).reshape(batch * q_len, h_q, d).contiguous()
    kf = k.transpose(1, 2).reshape(batch * q_len, h_kv, d).contiguous()
    vf = v.transpose(1, 2).reshape(batch * q_len, h_kv, d).contiguous()
    out = _varlen_attend_packed(qf, kf, vf, cu_seqlens, q_len, scale)
    return out.reshape(batch, q_len, h_q, d).transpose(1, 2)


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fuse gate_proj + up_proj into one GEMM on CUDA training batches (reads x once; same state_dict keys).
        if x.is_cuda and x.numel() >= 64 * x.shape[-1]:
            dt = _linear_dtype(x)
            w_gu = torch.cat([self.gate_proj.weight.to(dt), self.up_proj.weight.to(dt)], dim=0)
            gate, up = F.linear(x, w_gu).chunk(2, dim=-1)
            return self.down_proj(F.silu(gate) * up)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GatedAttention(nn.Module):
    """Causal attention with shared key/value heads, QK-norm, partial RoPE and an output gate."""

    def __init__(self, config: FishConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        d, h, hkv, hd = config.hidden_size, self.num_heads, self.num_kv_heads, self.head_dim
        self.q_proj = nn.Linear(d, h * hd * 2, bias=False)  # each head: [query | gate]
        self.k_proj = nn.Linear(d, hkv * hd, bias=False)
        self.v_proj = nn.Linear(d, hkv * hd, bias=False)
        self.o_proj = nn.Linear(h * hd, d, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(hd, config.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(hd, config.rms_norm_eps)

    def forward(self, x, cos, sin, cache: FishCache | None = None, layer_idx: int | None = None,
                doc_ids: torch.Tensor | None = None, cu_seqlens: torch.Tensor | None = None):
        batch, time, _ = x.shape
        q_width = self.num_heads * self.head_dim * 2
        kv_width = self.num_kv_heads * self.head_dim
        if cache is None and x.is_cuda and batch * time >= 64:
            dt = _linear_dtype(x)
            w_qkv = torch.cat(
                [self.q_proj.weight.to(dt), self.k_proj.weight.to(dt), self.v_proj.weight.to(dt)], dim=0
            )
            q_raw, k_raw, v_raw = torch.split(F.linear(x, w_qkv), [q_width, kv_width, kv_width], dim=-1)
        else:
            q_raw, k_raw, v_raw = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        query, gate = q_raw.view(batch, time, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        gate = gate.reshape(batch, time, -1)

        # Fast zero-transpose path for packed doc-isolated FlashAttention on sm_80+ CUDA:
        # keep q/k/v in [B, T, H, D] through QK-norm + RoPE so Inductor writes contiguous [B*T, H, D] directly.
        if (
            cache is None
            and doc_ids is not None
            and cu_seqlens is not None
            and _use_varlen(q_raw.device.type, q_raw.device.index, q_raw.dtype)
        ):
            cos_t = cos.transpose(1, 2) if cos.ndim == 4 else cos[:, None, :]
            sin_t = sin.transpose(1, 2) if sin.ndim == 4 else sin[:, None, :]
            q = apply_rope(self.q_norm(query), cos_t, sin_t).reshape(batch * time, self.num_heads, self.head_dim).contiguous()
            k = apply_rope(
                self.k_norm(k_raw.view(batch, time, self.num_kv_heads, self.head_dim)), cos_t, sin_t
            ).reshape(batch * time, self.num_kv_heads, self.head_dim).contiguous()
            v = v_raw.reshape(batch * time, self.num_kv_heads, self.head_dim).contiguous()
            out = _varlen_attend_packed(q, k, v, cu_seqlens, time, scale=self.head_dim**-0.5)
            out = out.reshape(batch, time, -1) * torch.sigmoid(gate)
            return self.o_proj(out)

        q = self.q_norm(query).transpose(1, 2)
        k = self.k_norm(k_raw.view(batch, time, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v_raw.view(batch, time, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:
            past = cache.layers[layer_idx]
            if past is not None:
                k = torch.cat([past["k"], k], dim=2)
                v = torch.cat([past["v"], v], dim=2)
            cache.layers[layer_idx] = {"k": k, "v": v}

        out = self._attend(
            q, k, v,
            doc_ids=doc_ids if cache is None else None,
            cu_seqlens=cu_seqlens if cache is None else None,
        )
        out = out.transpose(1, 2).reshape(batch, time, -1) * torch.sigmoid(gate)
        return self.o_proj(out)

    def _attend(self, q, k, v, doc_ids: torch.Tensor | None = None, cu_seqlens: torch.Tensor | None = None):
        q_len, k_len = q.shape[2], k.shape[2]
        groups = self.num_heads // self.num_kv_heads
        if groups > 1 and not q.is_cuda:  # CUDA kernels share heads natively; elsewhere copy them
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        extra = dict(scale=self.head_dim**-0.5, enable_gqa=groups > 1 and q.is_cuda)
        if q_len == k_len and doc_ids is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, **extra)
        if doc_ids is not None and q_len == k_len:
            if cu_seqlens is not None and _use_varlen(q.device.type, q.device.index, q.dtype):
                return _varlen_attend(q, k, v, cu_seqlens, scale=self.head_dim**-0.5)
            causal = torch.ones((q_len, k_len), dtype=torch.bool, device=q.device).tril()
            same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
            return F.scaled_dot_product_attention(q, k, v, attn_mask=same_doc[:, None] & causal[None, None], **extra)
        # Continuing from a cache: query i sits at position (k_len - q_len + i).
        allowed = torch.arange(k_len, device=q.device)[None, :] <= (
            torch.arange(q_len, device=q.device)[:, None] + (k_len - q_len)
        )
        return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, **extra)


def causal_depthwise_conv(x: torch.Tensor, weight: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Each channel's own short filter. x is [batch, channels, time + K - 1], already left-padded.

    The same as F.conv1d(x, weight, groups=channels). NVIDIA GPUs use that directly when doc_ids
    is None; with doc_ids (packed documents/conversations) or off CUDA, the K taps are added up
    directly so taps that cross a document boundary are zeroed without any host sync.
    """
    if x.is_cuda and doc_ids is None:
        return F.conv1d(x, weight, groups=x.shape[1])
    taps = weight.shape[-1]
    time = x.shape[-1] - taps + 1
    # Match x's dtype (bf16 under CUDA autocast) so fp32 master weights never promote DeltaNet q/k/v to fp32.
    w = weight[:, 0, :].to(x.dtype)  # [channels, K]
    if doc_ids is None:
        out = x[:, :, :time] * w[:, 0, None]
        for j in range(1, taps):
            out = out + x[:, :, j : j + time] * w[:, j, None]
        return out
    d_pad = F.pad(doc_ids, (taps - 1, 0), value=-1)
    out = x[:, :, :time] * (d_pad[:, :time] == doc_ids)[:, None, :] * w[:, 0, None]
    for j in range(1, taps):
        same = (d_pad[:, j : j + time] == doc_ids)[:, None, :]
        out = out + x[:, :, j : j + time] * same * w[:, j, None]
    return out


def _causal_depthwise_conv_btc(
    x: torch.Tensor, weight: torch.Tensor, doc_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Causal depthwise conv directly in token-major [batch, time, channels] layout.

    Equivalent to left-padding by K-1 and calling `causal_depthwise_conv` in [B, C, T],
    but avoids materializing two 400 MB transposes and a padded copy on every DeltaNet layer.
    Under torch.compile, Inductor fuses all K taps + SiLU + contiguous q/k/v split into one kernel.
    """
    taps = weight.shape[-1]
    time = x.shape[1]
    w = weight[:, 0, :].to(x.dtype)  # [channels, K]
    out = x * w[:, taps - 1]
    for lag in range(1, taps):
        if lag >= time:
            break
        prev = x[:, :-lag]
        if doc_ids is not None:
            same = (doc_ids[:, :-lag] == doc_ids[:, lag:]).unsqueeze(-1)
            term = prev * same * w[:, taps - 1 - lag]
        else:
            term = prev * w[:, taps - 1 - lag]
        out = out + F.pad(term, (0, 0, lag, 0))
    return out


class GatedDeltaNet(nn.Module):
    """Linear attention with a memory that forgets (g) and corrects itself (the delta rule)."""

    def __init__(self, config: FishConfig):
        super().__init__()
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.k_dim = config.linear_key_head_dim
        self.v_dim = config.linear_value_head_dim
        self.key_width = self.num_k_heads * self.k_dim
        self.value_width = self.num_v_heads * self.v_dim
        self.conv_dim = 2 * self.key_width + self.value_width
        self.conv_kernel = config.linear_conv_kernel
        self.backend = config.delta_backend
        self.chunk_size = config.chunk_size
        d = config.hidden_size
        conv_dim = self.conv_dim

        self.in_proj_qkv = nn.Linear(d, conv_dim, bias=False)  # [q | k | v]
        self.in_proj_z = nn.Linear(d, self.value_width, bias=False)  # output gate
        self.in_proj_b = nn.Linear(d, self.num_v_heads, bias=False)  # write strength, beta
        self.in_proj_a = nn.Linear(d, self.num_v_heads, bias=False)  # forgetting, via g
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, self.conv_kernel, groups=conv_dim, bias=False)
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.norm = GatedRMSNorm(self.v_dim, config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_width, d, bias=False)

    def forward(
        self,
        x,
        cache: FishCache | None = None,
        layer_idx: int | None = None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ):
        batch, time, _ = x.shape
        past = cache.layers[layer_idx] if cache is not None else None

        if cache is None:
            # Fuse qkv + b + a on CUDA training batches so x is read once and tiny width-16 a/b
            # GEMMs disappear; in_proj_z stays separate after fla so z never pins the qkv buffer.
            if x.is_cuda and batch * time >= 64:
                dt = _linear_dtype(x)
                w_qkvba = torch.cat(
                    [
                        self.in_proj_qkv.weight.to(dt),
                        self.in_proj_b.weight.to(dt),
                        self.in_proj_a.weight.to(dt),
                    ],
                    dim=0,
                )
                mixed, b_raw, a_raw = torch.split(
                    F.linear(x, w_qkvba), [self.conv_dim, self.num_v_heads, self.num_v_heads], dim=-1
                )
            else:
                mixed = self.in_proj_qkv(x)
                b_raw = self.in_proj_b(x)
                a_raw = self.in_proj_a(x)
            mixed = F.silu(_causal_depthwise_conv_btc(mixed, self.conv1d.weight, doc_ids=doc_ids))
            q, k, v = torch.split(mixed, [self.key_width, self.key_width, self.value_width], dim=-1)
            # Keep q/k/v contiguous inside the compiled graph so Inductor fuses conv+silu+split
            # into one kernel and fla performs zero input-guard copies.
            q = q.reshape(batch, time, self.num_k_heads, self.k_dim).contiguous()
            k = k.reshape(batch, time, self.num_k_heads, self.k_dim).contiguous()
            v = v.reshape(batch, time, self.num_v_heads, self.v_dim).contiguous()
            beta = b_raw.sigmoid().contiguous()
            g = -_upcast(self.A_log).exp() * F.softplus(_upcast(a_raw) + self.dt_bias)
        else:
            # Short causal convolution over q, k and v: each sees itself and the 3 tokens before it.
            mixed = self.in_proj_qkv(x).transpose(1, 2)  # [batch, channels, time]
            if past is None:
                mixed = F.pad(mixed, (self.conv_kernel - 1, 0))
            else:
                mixed = torch.cat([past["conv"].to(mixed.dtype), mixed], dim=-1)
            conv_state = mixed[:, :, -(self.conv_kernel - 1) :]
            mixed = F.silu(
                causal_depthwise_conv(mixed, self.conv1d.weight, doc_ids=doc_ids if past is None else None)
            ).transpose(1, 2)

            q, k, v = torch.split(mixed, [self.key_width, self.key_width, self.value_width], dim=-1)
            q = q.reshape(batch, time, self.num_k_heads, self.k_dim)
            k = k.reshape(batch, time, self.num_k_heads, self.k_dim)
            v = v.reshape(batch, time, self.num_v_heads, self.v_dim)
            beta = self.in_proj_b(x).sigmoid()
            g = -_upcast(self.A_log).exp() * F.softplus(_upcast(self.in_proj_a(x)) + self.dt_bias)

        out, state = gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            backend=self.backend,
            chunk_size=self.chunk_size,
            initial_state=past["state"] if past is not None else None,
            output_final_state=cache is not None,
            cu_seqlens=cu_seqlens if cache is None else None,
        )
        if cache is not None:
            cache.layers[layer_idx] = {"conv": conv_state, "state": state}

        z = self.in_proj_z(x).reshape(batch, time, self.num_v_heads, self.v_dim)
        out = self.norm(out, z).reshape(batch, time, -1)
        return self.out_proj(out)


class DecoderLayer(nn.Module):
    """norm -> mixer (DeltaNet or attention) -> add, then norm -> feed-forward -> add.

    The feed-forward is a SwiGLU, or with config.num_experts > 0 (and not force_dense) a mixture
    of experts (moe.SparseMoeBlock), whose router scores are appended to `router_logits`.
    """

    def __init__(self, config: FishConfig, layer_type: str, force_dense: bool = False):
        super().__init__()
        self.layer_type = layer_type
        if layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config)
        else:
            self.self_attn = GatedAttention(config)
        self.is_moe = config.num_experts > 0 and not force_dense
        if self.is_moe:
            from .moe import SparseMoeBlock  # imported here: moe.py builds on this module's SwiGLU

            self.mlp = SparseMoeBlock(config)
        else:
            self.mlp = SwiGLU(config.hidden_size, config.intermediate_size)
        self.input_layernorm = ZeroCenteredRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        x,
        cos,
        sin,
        cache: FishCache | None = None,
        layer_idx: int | None = None,
        router_logits: list | None = None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ):
        h = self.input_layernorm(x)
        if self.layer_type == "linear_attention":
            h = self.linear_attn(h, cache, layer_idx, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
        else:
            h = self.self_attn(h, cos, sin, cache, layer_idx, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
        x = x + h
        if not self.is_moe:
            return x + self.mlp(self.post_attention_layernorm(x))
        h, logits = self.mlp(self.post_attention_layernorm(x))
        if router_logits is not None:
            router_logits.append(logits)
        return x + h

