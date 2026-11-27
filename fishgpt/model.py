"""fishgpt: the Qwen3.5 language model design, built from scratch.

    tokens -> embedding -> 24 x DecoderLayer -> final norm -> output layer (shares the embedding)
                           (layers 3, 7, 11, ... are gated attention; the rest Gated DeltaNet)

An optional multi-token-prediction (MTP) head predicts the token after next. It reads the
main model's last hidden state at position t together with the embedding of token t+1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache import FishCache
from .config import FishConfig
from .layers import DecoderLayer, GatedDeltaNet, GatedRMSNorm, RotaryEmbedding, ZeroCenteredRMSNorm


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

    def num_params(self, include_mtp: bool = True) -> int:
        return sum(p.numel() for name, p in self.named_parameters() if include_mtp or not name.startswith("mtp."))

    # ---- running ------------------------------------------------------------------------

    def output_layer(self, h: torch.Tensor) -> torch.Tensor:
        weight = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        return F.linear(h, weight)

    def forward(
        self, input_ids: torch.Tensor, cache: FishCache | None = None, return_mtp: bool = False
    ) -> FishOutput:
        batch, time = input_ids.shape
        start = cache.seq_len if cache is not None else 0
        positions = torch.arange(start, start + time, device=input_ids.device)

        h = self.embed_tokens(input_ids)
        cos, sin = self.rotary(positions, h.dtype)
        for i, layer in enumerate(self.layers):
            h = layer(h, cos, sin, cache, i)
        if cache is not None:
            cache.seq_len += time

        logits = self.output_layer(self.norm(h))
        mtp_logits = self._mtp(input_ids, h, positions) if (return_mtp and self.mtp is not None) else None
        return FishOutput(logits=logits, hidden=h, mtp_logits=mtp_logits)

    def _mtp(self, input_ids: torch.Tensor, hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Position t combines hidden[t] with the embedding of token t+1, and predicts token t+2."""
        cfg = self.config
        h = hidden if cfg.mtp_hidden == "pre_norm" else self.norm(hidden)
        e = self.mtp.pre_fc_norm_embedding(self.embed_tokens(input_ids[:, 1:]))
        h = self.mtp.pre_fc_norm_hidden(h[:, :-1])
        x = self.mtp.fc(torch.cat([e, h] if cfg.mtp_concat_order == "embed_first" else [h, e], dim=-1))
        cos, sin = self.rotary(positions[1:], x.dtype)
        for layer in self.mtp.layers:
            x = layer(x, cos, sin)
        return self.output_layer(self.mtp.norm(x))

    def loss(self, input_ids: torch.Tensor, mtp_weight: float = 0.0) -> tuple[torch.Tensor, dict]:
        """Next-token cross-entropy, plus mtp_weight x the token-after-next loss if asked for."""
        out = self(input_ids, return_mtp=mtp_weight > 0)
        main = F.cross_entropy(out.logits[:, :-1].flatten(0, 1).float(), input_ids[:, 1:].flatten())
        parts = {"main": main.detach()}
        total = main
        if mtp_weight > 0 and out.mtp_logits is not None and input_ids.shape[1] > 2:
            mtp = F.cross_entropy(out.mtp_logits[:, :-1].flatten(0, 1).float(), input_ids[:, 2:].flatten())
            parts["mtp"] = mtp.detach()
            total = total + mtp_weight * mtp
        return total, parts


def describe(model: FishGPT) -> str:
    cfg = model.config
    n_attn = cfg.layer_types.count("full_attention")
    body = model.num_params(include_mtp=False) - cfg.vocab_size * cfg.hidden_size
    return (
        f"width {cfg.hidden_size}, {cfg.num_layers} layers ({cfg.num_layers - n_attn} DeltaNet + {n_attn} attention), "
        f"vocab {cfg.vocab_size:,}: {model.num_params(include_mtp=False) / 1e6:.1f}M parameters "
        f"({body / 1e6:.1f}M in the layers), plus {(model.num_params() - model.num_params(False)) / 1e6:.1f}M MTP"
    )
