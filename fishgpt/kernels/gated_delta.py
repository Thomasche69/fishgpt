"""The gated delta rule: the memory update inside a Gated DeltaNet layer.

Each head keeps a memory matrix S (key_dim x value_dim). For every token t:

    S = exp(g_t) * S                           # forget a little (g_t <= 0)
    S = S + k_t outer beta_t * (v_t - S^T k_t)  # correct what the memory gets wrong about k_t
    o_t = S^T q_t                              # read the memory with the query

Three interchangeable versions compute this, all with the same inputs and outputs:

- `recurrent_gated_delta_rule`: one token at a time, exactly the lines above. It is the
  definition the others are checked against, and the fastest way to add one token while
  generating.
- `chunk_gated_delta_rule`: plain PyTorch, 64 tokens at a time. Within a chunk, the updates
  are folded into a few matrix multiplies by solving one small triangular system (the "UT
  transform"); only the hand-off between chunks is sequential. Runs on CPU, Apple GPUs and
  CUDA.
- `fla_gated_delta_rule`: the Triton kernel from flash-linear-attention, for NVIDIA GPUs.

Shapes: q, k [batch, time, key_heads, key_dim]; v [batch, time, value_heads, value_dim];
g, beta [batch, time, value_heads]; state [batch, value_heads, key_dim, value_dim].
When there are more value heads than key heads, each key head serves a run of
consecutive value heads.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _prepare(q, k, v, g, beta, use_qk_l2norm, scale):
    """Shared set-up: match head counts, move to [batch, heads, time, dim] in fp32 (or fp64)."""
    key_heads, value_heads = k.shape[2], v.shape[2]
    if value_heads != key_heads:
        q = q.repeat_interleave(value_heads // key_heads, dim=2)
        k = k.repeat_interleave(value_heads // key_heads, dim=2)
    compute = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, v, g, beta = (x.transpose(1, 2).to(compute).contiguous() for x in (q, k, v, g, beta))
    if use_qk_l2norm:
        q, k = l2norm(q), l2norm(k)
    q = q * (scale if scale is not None else q.shape[-1] ** -0.5)
    return q, k, v, g, beta


def recurrent_gated_delta_rule(
    q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm=True, scale=None, cu_seqlens=None
):
    if cu_seqlens is not None:
        if initial_state is not None or output_final_state:
            raise ValueError("cu_seqlens does not support initial_state/output_final_state")
        batch, time = q.shape[:2]
        flat = [x.reshape(1, batch * time, *x.shape[2:]) for x in (q, k, v, g, beta)]
        bounds = cu_seqlens.tolist()
        pieces = [
            recurrent_gated_delta_rule(*[x[:, a:b] for x in flat], use_qk_l2norm=use_qk_l2norm, scale=scale)[0]
            for a, b in zip(bounds[:-1], bounds[1:])
        ]
        return torch.cat(pieces, dim=1).reshape(batch, time, v.shape[2], v.shape[3]), None
    out_dtype = q.dtype
    q, k, v, g, beta = _prepare(q, k, v, g, beta, use_qk_l2norm, scale)
    batch, heads, time, key_dim = k.shape
    value_dim = v.shape[-1]
    if initial_state is None:
        state = q.new_zeros(batch, heads, key_dim, value_dim)
    else:
        state = initial_state.to(q.dtype)
    outputs = []
    for t in range(time):
        state = state * g[:, :, t].exp()[..., None, None]
        predicted = torch.einsum("bhkv,bhk->bhv", state, k[:, :, t])
        delta = (v[:, :, t] - predicted) * beta[:, :, t, None]
        state = state + k[:, :, t, :, None] * delta[:, :, None, :]
        outputs.append(torch.einsum("bhkv,bhk->bhv", state, q[:, :, t]))
    out = torch.stack(outputs, dim=2).transpose(1, 2).to(out_dtype)
    return out, (state if output_final_state else None)


def chunk_gated_delta_rule(
    q, k, v, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm=True, scale=None,
    cu_seqlens=None,
):
    if cu_seqlens is not None:
        if initial_state is not None or output_final_state:
            raise ValueError("cu_seqlens does not support initial_state/output_final_state")
        batch, time = q.shape[:2]
        flat = [x.reshape(1, batch * time, *x.shape[2:]) for x in (q, k, v, g, beta)]
        bounds = cu_seqlens.tolist()
        pieces = [
            chunk_gated_delta_rule(
                *[x[:, a:b] for x in flat], chunk_size=chunk_size, use_qk_l2norm=use_qk_l2norm, scale=scale
            )[0]
            for a, b in zip(bounds[:-1], bounds[1:])
        ]
        return torch.cat(pieces, dim=1).reshape(batch, time, v.shape[2], v.shape[3]), None
    out_dtype = q.dtype
    q, k, v, g, beta = _prepare(q, k, v, g, beta, use_qk_l2norm, scale)
    batch, heads, time, key_dim = k.shape
    value_dim = v.shape[-1]
    C = chunk_size

    # Pad the sequence to whole chunks. Padded tokens have beta = 0 (write nothing) and
    # g = 0 (forget nothing), so they leave the memory untouched.
    pad = (C - time % C) % C
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = (F.pad(x, (0, pad)) for x in (g, beta))
    n_chunks = (time + pad) // C
    q, k, v = (x.reshape(batch, heads, n_chunks, C, -1) for x in (q, k, v))
    g, beta = (x.reshape(batch, heads, n_chunks, C) for x in (g, beta))

    # gamma[i] = total log-forgetting from the start of the chunk up to token i.
    gamma = g.cumsum(dim=-1)
    # decay[i, j] = exp(gamma[i] - gamma[j]): how much of token j's write survives to token i.
    # Only j <= i is meaningful; the rest is masked before exp so it can't overflow.
    causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    decay = (gamma[..., :, None] - gamma[..., None, :]).masked_fill(~causal, float("-inf")).exp()

    k_beta = k * beta[..., None]
    v_beta = v * beta[..., None]

    # Within a chunk, token i's write u_i depends on the writes before it:
    #   u_i = beta_i * (v_i - [memory at chunk start, decayed]^T k_i - sum_{j<i} decay[i,j] (k_i.k_j) u_j)
    # That is a lower-triangular system (I + A) u = rhs with A[i, j] = beta_i decay[i,j] k_i.k_j.
    A = (k_beta @ k.transpose(-1, -2)) * decay
    A = A.tril(-1)
    solve = lambda rhs: torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
    u_from_v = solve(v_beta)  # the part of u that comes from this chunk's values
    w = solve(k_beta * gamma.exp()[..., None])  # how u depends on the memory at chunk start

    attn = (q @ k.transpose(-1, -2)) * decay  # within-chunk query/key scores, causal
    q_decayed = q * gamma.exp()[..., None]  # queries reading the start-of-chunk memory
    k_decayed = k * (gamma[..., -1:] - gamma).exp()[..., None]  # writes, decayed to chunk end
    chunk_decay = gamma[..., -1].exp()[..., None, None]

    if initial_state is None:
        state = q.new_zeros(batch, heads, key_dim, value_dim)
    else:
        state = initial_state.to(q.dtype)
    outputs = []
    for n in range(n_chunks):
        u = u_from_v[:, :, n] - w[:, :, n] @ state
        outputs.append(q_decayed[:, :, n] @ state + attn[:, :, n] @ u)
        state = state * chunk_decay[:, :, n] + k_decayed[:, :, n].transpose(-1, -2) @ u

    out = torch.cat(outputs, dim=2)[:, :, :time]
    out = out.transpose(1, 2).to(out_dtype)
    return out, (state if output_final_state else None)


_FLA_CHUNK = None
_FLA_CHECKED = False


@torch.compiler.assume_constant_result
def fla_available() -> bool:
    global _FLA_CHUNK, _FLA_CHECKED
    if not _FLA_CHECKED:
        _FLA_CHECKED = True
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk

            _FLA_CHUNK = fla_chunk
        except Exception:
            _FLA_CHUNK = None
    return _FLA_CHUNK is not None


@torch.compiler.disable
def fla_gated_delta_rule(
    q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm=True, scale=None, cu_seqlens=None
):
    # From the fla-core package (0.6.0 checked). It takes the same [batch, time, heads, dim]
    # layout and handles more value heads than key heads itself. Runs outside TorchDynamo so
    # varying cu_seqlens lengths never trigger recompiles or eager fallback.
    if not fla_available():
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk
    else:
        fla_chunk = _FLA_CHUNK

    if cu_seqlens is not None:
        batch, time = q.shape[:2]
        out, state = fla_chunk(
            q.reshape(1, batch * time, *q.shape[2:]),
            k.reshape(1, batch * time, *k.shape[2:]),
            v.reshape(1, batch * time, *v.shape[2:]),
            g=g.float().reshape(1, batch * time, *g.shape[2:]),
            beta=beta.reshape(1, batch * time, *beta.shape[2:]),
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
            cu_seqlens=cu_seqlens.to(device=q.device, dtype=torch.long),
        )
        return out.reshape(batch, time, v.shape[2], v.shape[3]), state

    return fla_chunk(
        q,
        k,
        v,
        g=g.float(),
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm,
    )


def gated_delta_rule(
    q, k, v, g, beta, backend="auto", chunk_size=64, initial_state=None, output_final_state=False, cu_seqlens=None
):
    """Pick a version. "auto": one token -> recurrent; NVIDIA GPU with fla -> fla; else chunked."""
    if backend == "auto":
        if q.shape[1] == 1 and cu_seqlens is None:
            backend = "recurrent"
        elif q.is_cuda and fla_available():
            backend = "fla"
        else:
            backend = "chunked"
    if backend == "recurrent":
        return recurrent_gated_delta_rule(q, k, v, g, beta, initial_state, output_final_state, cu_seqlens=cu_seqlens)
    if backend == "chunked":
        return chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size, initial_state, output_final_state, cu_seqlens=cu_seqlens
        )
    if backend == "fla":
        return fla_gated_delta_rule(q, k, v, g, beta, initial_state, output_final_state, cu_seqlens=cu_seqlens)
    raise ValueError(f"unknown backend {backend!r}")
