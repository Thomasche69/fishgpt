"""fishgpt: the Qwen3.5 language model design, built from scratch.

    tokens -> embedding -> 24 x DecoderLayer -> final norm -> output layer (shares the embedding)
                           (layers 3, 7, 11, ... are gated attention; the rest Gated DeltaNet)

An optional multi-token-prediction (MTP) head predicts the token after next. It reads the
main model's last hidden state at position t together with the embedding of token t+1.

With config.num_experts > 0, every layer's feed-forward is a mixture of experts (moe.py), and
the loss adds a load-balancing term.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache import FishCache
from .config import FishConfig
from .layers import DecoderLayer, GatedDeltaNet, GatedRMSNorm, RotaryEmbedding, ZeroCenteredRMSNorm
from .moe import SparseMoeBlock, balance_loss, expert_counts, router_z_loss


@dataclass
class FishOutput:
    logits: torch.Tensor  # [batch, time, vocab]: position t predicts token t+1
    hidden: torch.Tensor  # [batch, time, width]: last layer's output, before the final norm
    mtp_logits: torch.Tensor | None = None  # [batch, time-1, vocab]: position t predicts token t+2


class MTP(nn.Module):
    def __init__(self, config: FishConfig):
        super().__init__()
        d = config.hidden_size
        self.pre_fc_norm_embedding = ZeroCenteredRMSNorm(d, config.rms_norm_eps)
        self.pre_fc_norm_hidden = ZeroCenteredRMSNorm(d, config.rms_norm_eps)
        self.fc = nn.Linear(2 * d, d, bias=False)
        # Always dense SwiGLU (even on MoE models, as in DeepSeek-V3) so MTP never adds unbalanced experts.
        self.layers = nn.ModuleList(
            DecoderLayer(config, "full_attention", force_dense=True) for _ in range(config.mtp_num_layers)
        )
        self.norm = ZeroCenteredRMSNorm(d, config.rms_norm_eps)


class FishGPT(nn.Module):
    def __init__(self, config: FishConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(config, kind) for kind in config.layer_types)
        self.norm = ZeroCenteredRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary = RotaryEmbedding(config)
        self.lm_head = None if config.tie_word_embeddings else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp = MTP(config) if config.mtp_num_layers > 0 else None
        self.apply(self._init_weights)

    # ---- set-up -------------------------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        """Starting weights for training from scratch, following Hugging Face's Qwen3.5 setup."""
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, ZeroCenteredRMSNorm):
            nn.init.zeros_(module.weight)
        elif isinstance(module, GatedRMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, GatedDeltaNet):
            with torch.no_grad():
                nn.init.ones_(module.dt_bias)
                module.A_log.copy_(torch.empty_like(module.A_log).uniform_(0.01, 16).log_())
        elif isinstance(module, SparseMoeBlock):  # its router and stacked experts aren't nn.Linear
            for weight in (module.gate.weight, module.experts.gate_up_proj, module.experts.down_proj):
                nn.init.normal_(weight, mean=0.0, std=std)

    def num_params(self, include_mtp: bool = True) -> int:
        return sum(p.numel() for name, p in self.named_parameters() if include_mtp or not name.startswith("mtp."))

    def num_active_params(self, include_mtp: bool = False) -> int:
        """The parameters one token uses: all of them, except in each MoE layer the routed
        experts it isn't sent to (it uses num_experts_per_tok of them, plus the shared expert,
        the router and the shared expert's gate). The same as num_params for a dense model."""
        cfg = self.config
        unused = 0
        for name, module in self.named_modules():
            if isinstance(module, SparseMoeBlock) and (include_mtp or not name.startswith("mtp.")):
                per_expert = (module.experts.gate_up_proj.numel() + module.experts.down_proj.numel()) // cfg.num_experts
                unused += (cfg.num_experts - cfg.num_experts_per_tok) * per_expert
        return self.num_params(include_mtp) - unused

    # ---- running ------------------------------------------------------------------------

    def output_layer(self, h: torch.Tensor) -> torch.Tensor:
        weight = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        return F.linear(h, weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: FishCache | None = None,
        return_mtp: bool = False,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> FishOutput:
        h, positions = self._trunk(input_ids, cache, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
        logits = self.output_layer(self.norm(h))
        mtp_logits = None
        if return_mtp and self.mtp is not None:
            mtp_logits = self.output_layer(self._mtp_hidden(input_ids, h, positions, doc_ids=doc_ids))
        return FishOutput(logits=logits, hidden=h, mtp_logits=mtp_logits)

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token lookup; stays in the active CUDA autocast dtype (bf16) so the residual stream doesn't stay fp32."""
        h = self.embed_tokens(input_ids)
        if h.is_cuda and torch.is_autocast_enabled("cuda"):
            h = h.to(torch.get_autocast_dtype("cuda"))
        return h

    def _trunk(
        self,
        input_ids: torch.Tensor,
        cache: FishCache | None = None,
        router_logits: list | None = None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ):
        """Embedding and all decoder layers: the last hidden state, before the final norm.
        Given a list, an MoE model's layers append their router scores to it, in order.
        With `doc_ids` [batch, time] (training only), resets RoPE positions, attention masks,
        conv1d taps and DeltaNet recurrent states at every document/conversation boundary."""
        time = input_ids.shape[1]
        if doc_ids is not None and cache is None:
            positions = positions_from_doc_ids(doc_ids)
            if cu_seqlens is None:
                cu_seqlens = cu_seqlens_from_doc_ids(doc_ids)
        else:
            start = cache.seq_len if cache is not None else 0
            positions = torch.arange(start, start + time, device=input_ids.device)
        h = self._embed(input_ids)
        cos, sin = self.rotary(positions, h.dtype)
        for i, layer in enumerate(self.layers):
            h = layer(
                h, cos, sin, cache, i if cache is not None else None, router_logits,
                doc_ids=doc_ids, cu_seqlens=cu_seqlens,
            )
        if cache is not None:
            cache.seq_len += time
        return h, positions

    def _mtp_hidden(
        self,
        input_ids: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Position t combines hidden[t] with the embedding of token t+1; its output predicts token t+2."""
        cfg = self.config
        h = hidden if cfg.mtp_hidden == "pre_norm" else self.norm(hidden)
        e = self.mtp.pre_fc_norm_embedding(self._embed(input_ids[:, 1:]))
        h = self.mtp.pre_fc_norm_hidden(h[:, :-1])
        x = self.mtp.fc(torch.cat([e, h] if cfg.mtp_concat_order == "embed_first" else [h, e], dim=-1))
        pos = positions[:, 1:] if positions.ndim == 2 else positions[1:]
        cos, sin = self.rotary(pos, x.dtype)
        # Slot t mixes h[t] (doc_ids[t]) and embed[t+1] (doc_ids[t+1]). Using doc_ids[:, :-1]
        # assigns any cross-boundary slot to the ending document so the next document never
        # attends to it (and causal masking prevents earlier slots from seeing it).
        mtp_docs = doc_ids[:, :-1] if doc_ids is not None else None
        if mtp_docs is not None and cu_seqlens is None:
            cu_seqlens = cu_seqlens_from_doc_ids(mtp_docs)
        for layer in self.mtp.layers:
            x = layer(x, cos, sin, doc_ids=mtp_docs, cu_seqlens=cu_seqlens)
        return self.mtp.norm(x)

    def loss(
        self,
        input_ids: torch.Tensor,
        mtp_weight: float = 0.0,
        chunk_tokens: int = 4096,
        loss_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        mtp_cu_seqlens: torch.Tensor | None = None,
        use_liger: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """Next-token cross-entropy, plus mtp_weight x the token-after-next loss if asked for.

        `loss_mask` (same shape as input_ids) marks the tokens the model should learn to
        produce; the chat stage marks only the assistant's replies. Each loss is the mean over
        the marked tokens it predicts. Without a mask, every token counts (except cross-document
        predictions when `doc_ids` is given).

        `doc_ids` [batch, time] isolates packed documents or conversations across RoPE,
        GatedAttention, DeltaNet conv1d and DeltaNet recurrence (pass precomputed `cu_seqlens`
        from the CPU loader to avoid host syncs inside torch.compile).
        """

        def targets(shift: int) -> torch.Tensor:
            t = input_ids[:, shift:]
            if loss_mask is not None:
                t = t.masked_fill(~loss_mask[:, shift:].bool(), IGNORE)
            if doc_ids is not None:
                same = doc_ids[:, shift:] == doc_ids[:, :-shift]
                t = t.masked_fill(~same, IGNORE)
            return t

        router_logits = [] if self.config.num_experts > 0 else None
        h, positions = self._trunk(input_ids, router_logits=router_logits, doc_ids=doc_ids, cu_seqlens=cu_seqlens)
        weight = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        main = chunked_cross_entropy(self.norm(h)[:, :-1], weight, targets(1), chunk_tokens, use_liger=use_liger)
        parts = {"main": main.detach()}
        total = main
        if mtp_weight > 0 and self.mtp is not None and input_ids.shape[1] > 2:
            mtp_h = self._mtp_hidden(
                input_ids, h, positions, doc_ids=doc_ids, cu_seqlens=mtp_cu_seqlens
            )[:, :-1]
            mtp = chunked_cross_entropy(mtp_h, weight, targets(2), chunk_tokens, use_liger=use_liger)
            parts["mtp"] = mtp.detach()
            total = total + mtp_weight * mtp
        if router_logits is not None:
            top_k = self.config.num_experts_per_tok
            balance = balance_loss(router_logits, top_k)
            parts["balance"] = balance.detach()
            parts["expert_counts"] = expert_counts(router_logits, top_k)
            total = total + self.config.router_aux_loss_coef * balance
            if self.config.router_z_loss_coef > 0:
                z = router_z_loss(router_logits)
                parts["z_loss"] = z.detach()
                total = total + self.config.router_z_loss_coef * z
        return total, parts


IGNORE = -100  # a target the loss skips (F.cross_entropy's ignore_index)


def doc_ids_from_eos(input_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Assign incrementing segment IDs per row; a new segment begins immediately after `eos_id`."""
    ended = input_ids == eos_id
    starts = F.pad(ended[:, :-1], (1, 0), value=False)
    return starts.cumsum(dim=1)


def positions_from_doc_ids(doc_ids: torch.Tensor) -> torch.Tensor:
    """0-indexed token positions inside each document/conversation segment (no host syncs)."""
    batch, time = doc_ids.shape
    idx = torch.arange(time, device=doc_ids.device).expand(batch, time)
    new_seg = torch.ones((batch, time), dtype=torch.bool, device=doc_ids.device)
    if time > 1:
        new_seg[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    seg_start = torch.where(new_seg, idx, 0).cummax(dim=1).values
    return idx - seg_start


def cu_seqlens_from_doc_ids(doc_ids: torch.Tensor) -> torch.Tensor:
    """1-D cumulative segment offsets for the flattened [1, batch*time] layout expected by fla."""
    batch, time = doc_ids.shape
    new_seg = torch.ones((batch, time), dtype=torch.bool, device=doc_ids.device)
    if time > 1:
        new_seg[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    starts = torch.nonzero(new_seg.reshape(-1), as_tuple=False).squeeze(-1)
    end = starts.new_tensor([batch * time])
    return torch.cat([starts, end]).to(torch.long)

_LIGER_CE = None
_LIGER_CHECKED = False


def liger_available() -> bool:
    global _LIGER_CE, _LIGER_CHECKED
    if not _LIGER_CHECKED:
        _LIGER_CHECKED = True
        try:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

            _LIGER_CE = LigerFusedLinearCrossEntropyLoss(ignore_index=IGNORE, reduction="mean")
        except Exception:
            _LIGER_CE = None
    return _LIGER_CE is not None


@torch.compiler.assume_constant_result
def _use_liger(is_cuda: bool) -> bool:
    return is_cuda and liger_available()


@torch.compiler.disable
def _liger_cross_entropy(h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Run Liger's hand-fused Triton+cuBLAS autograd CE eagerly outside TorchDynamo.

    Tracing inside LigerFusedLinearCrossEntropyFunction breaks on `.item()`, corrupts the
    compiled loss, and hits an Inductor `aten.addmm.dtype` / `tuned_addmm` lowering bug on
    PyTorch 2.x.
    """
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else h.dtype
    return _LIGER_CE(weight.to(dt), h.to(dt).contiguous(), targets.contiguous())


def _cross_entropy_sum(h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h, weight)
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))  # at least fp32; fp64 stays fp64
    return F.cross_entropy(logits, targets, reduction="sum", ignore_index=IGNORE)


def chunked_cross_entropy(
    h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk_tokens: int, use_liger: bool = True
) -> torch.Tensor:
    """Mean cross-entropy of F.linear(h, weight) against the targets that aren't IGNORE,
    without ever holding all the scores. Uses Liger's fused linear cross-entropy on CUDA when
    installed (no backward vocab recomputation); falls back to checkpointed chunks everywhere else.
    0 when every target is IGNORE."""
    h = h.reshape(-1, h.shape[-1])
    targets = targets.reshape(-1)
    if use_liger and _use_liger(h.is_cuda):
        return _liger_cross_entropy(h, weight, targets)

    from torch.utils.checkpoint import checkpoint

    total = h.new_zeros((), dtype=torch.float32)
    for start in range(0, h.shape[0], chunk_tokens):
        end = start + chunk_tokens
        total = total + checkpoint(_cross_entropy_sum, h[start:end], weight, targets[start:end], use_reentrant=False)
    return total / (targets != IGNORE).sum().clamp(min=1)


def describe(model: FishGPT) -> str:
    cfg = model.config
    n_attn = cfg.layer_types.count("full_attention")
    body = model.num_params(include_mtp=False) - cfg.vocab_size * cfg.hidden_size
    active = f" ({model.num_active_params() / 1e6:.1f}M active per token)" if cfg.num_experts > 0 else ""
    return (
        f"width {cfg.hidden_size}, {cfg.num_layers} layers ({cfg.num_layers - n_attn} DeltaNet + {n_attn} attention), "
        f"vocab {cfg.vocab_size:,}: {model.num_params(include_mtp=False) / 1e6:.1f}M parameters{active} "
        f"({body / 1e6:.1f}M in the layers), plus {(model.num_params() - model.num_params(False)) / 1e6:.1f}M MTP"
    )
