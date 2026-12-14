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
from .moe import SparseMoeBlock, balance_loss, expert_counts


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
        self.layers = nn.ModuleList(DecoderLayer(config, "full_attention") for _ in range(config.mtp_num_layers))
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
        self, input_ids: torch.Tensor, cache: FishCache | None = None, return_mtp: bool = False
    ) -> FishOutput:
        h, positions = self._trunk(input_ids, cache)
        logits = self.output_layer(self.norm(h))
        mtp_logits = None
        if return_mtp and self.mtp is not None:
            mtp_logits = self.output_layer(self._mtp_hidden(input_ids, h, positions))
        return FishOutput(logits=logits, hidden=h, mtp_logits=mtp_logits)

    def _trunk(self, input_ids: torch.Tensor, cache: FishCache | None = None, router_logits: list | None = None):
        """Embedding and all decoder layers: the last hidden state, before the final norm.
        Given a list, an MoE model's layers append their router scores to it, in order."""
        time = input_ids.shape[1]
        start = cache.seq_len if cache is not None else 0
        positions = torch.arange(start, start + time, device=input_ids.device)
        h = self.embed_tokens(input_ids)
        cos, sin = self.rotary(positions, h.dtype)
        for i, layer in enumerate(self.layers):
            h = layer(h, cos, sin, cache, i, router_logits)
        if cache is not None:
            cache.seq_len += time
        return h, positions

    def _mtp_hidden(self, input_ids: torch.Tensor, hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Position t combines hidden[t] with the embedding of token t+1; its output predicts token t+2."""
        cfg = self.config
        h = hidden if cfg.mtp_hidden == "pre_norm" else self.norm(hidden)
        e = self.mtp.pre_fc_norm_embedding(self.embed_tokens(input_ids[:, 1:]))
        h = self.mtp.pre_fc_norm_hidden(h[:, :-1])
        x = self.mtp.fc(torch.cat([e, h] if cfg.mtp_concat_order == "embed_first" else [h, e], dim=-1))
        cos, sin = self.rotary(positions[1:], x.dtype)
        for layer in self.mtp.layers:
            x = layer(x, cos, sin)
        return self.mtp.norm(x)

    def loss(self, input_ids: torch.Tensor, mtp_weight: float = 0.0, chunk_tokens: int = 4096,
             loss_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        """Next-token cross-entropy, plus mtp_weight x the token-after-next loss if asked for.

        `loss_mask` (same shape as input_ids) marks the tokens the model should learn to
        produce; the chat stage marks only the assistant's replies. Each loss is the mean over
        the marked tokens it predicts. Without a mask, every token counts.

        The output layer's scores (one per vocabulary entry, for every token) are by far the
        biggest tensor in training: batch 8 x 1024 tokens x 49,152 entries is 1.6 GB in fp32,
        and cross-entropy keeps more copies for the backward pass. So the loss is computed
        `chunk_tokens` tokens at a time, and each chunk's scores are recomputed during the
        backward pass instead of kept. Same result, a fraction of the memory.

        An MoE model adds router_aux_loss_coef x the balancing loss (moe.balance_loss over the
        main layers' routers, not the MTP head's). It reports that loss before the weight as
        parts["balance"], and parts["expert_counts"]: token copies per (layer, expert).
        """

        def targets(shift: int) -> torch.Tensor:
            t = input_ids[:, shift:]
            return t if loss_mask is None else t.masked_fill(~loss_mask[:, shift:].bool(), IGNORE)

        router_logits = [] if self.config.num_experts > 0 else None
        h, positions = self._trunk(input_ids, router_logits=router_logits)
        weight = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        main = chunked_cross_entropy(self.norm(h)[:, :-1], weight, targets(1), chunk_tokens)
        parts = {"main": main.detach()}
        total = main
        if mtp_weight > 0 and self.mtp is not None and input_ids.shape[1] > 2:
            mtp_h = self._mtp_hidden(input_ids, h, positions)[:, :-1]
            mtp = chunked_cross_entropy(mtp_h, weight, targets(2), chunk_tokens)
            parts["mtp"] = mtp.detach()
            total = total + mtp_weight * mtp
        if router_logits is not None:
            top_k = self.config.num_experts_per_tok
            balance = balance_loss(router_logits, top_k)
            parts["balance"] = balance.detach()
            parts["expert_counts"] = expert_counts(router_logits, top_k)
            total = total + self.config.router_aux_loss_coef * balance
        return total, parts


IGNORE = -100  # a target the loss skips (F.cross_entropy's ignore_index)


def _cross_entropy_sum(h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h, weight)
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))  # at least fp32; fp64 stays fp64
    return F.cross_entropy(logits, targets, reduction="sum", ignore_index=IGNORE)


def chunked_cross_entropy(h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk_tokens: int) -> torch.Tensor:
    """Mean cross-entropy of F.linear(h, weight) against the targets that aren't IGNORE,
    without ever holding all the scores. 0 when every target is IGNORE."""
    from torch.utils.checkpoint import checkpoint

    h = h.reshape(-1, h.shape[-1])
    targets = targets.reshape(-1)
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
