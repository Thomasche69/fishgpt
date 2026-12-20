"""Model settings for fishgpt, plus the presets in PRESETS.

The design copies the Qwen3.5-0.8B language model. `qwen35_08b()` is that exact shape (used
only to check our code against Qwen's real weights); `fish_s()`, `fish_m()` and `fish_l()` are
the same design sized for training on one GPU; `fish_s_moe()` and `fish_m_moe()` are `fish_s`
and `fish_m` with a 64-expert mixture of experts in place of each dense feed-forward block.
"""

from dataclasses import asdict, dataclass, field, replace


@dataclass
class FishConfig:
    vocab_size: int = 248320
    hidden_size: int = 1024
    num_layers: int = 24
    intermediate_size: int = 3584  # feed-forward width
    full_attention_interval: int = 4  # every 4th layer is attention, the rest Gated DeltaNet

    # Gated attention layers
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25  # RoPE turns only this share of each head
    rope_theta: float = 10_000_000.0

    # Gated DeltaNet layers
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel: int = 4
    chunk_size: int = 64  # sequence chunk length for the chunked delta-rule kernel
    delta_backend: str = "auto"  # "auto", "chunked", "recurrent" or "fla"

    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02

    # Multi-token prediction: an extra layer that predicts the token after next.
    mtp_num_layers: int = 1  # 0 turns it off
    # How MTP combines its inputs. No reference code exists, so these were settled by testing
    # every combination against Qwen's real weights (tests/test_qwen_reference.py): the
    # embedding goes first, and MTP reads the main model's hidden state after the final norm.
    mtp_concat_order: str = "embed_first"
    mtp_hidden: str = "post_norm"

    # Mixture of experts: 0 experts means the dense feed-forward.
    num_experts: int = 0
    num_experts_per_tok: int = 4
    moe_intermediate_size: int = 0  # each expert's width
    shared_expert_intermediate_size: int = 0  # the always-on shared expert's width
    router_aux_loss_coef: float = 0.01  # weight of the load-balancing loss
    router_z_loss_coef: float = 0.0  # optional router z-loss (e.g. 1e-3 stabilizes bf16 MoE routing)

    # Filled in by __post_init__
    layer_types: list[str] = field(default_factory=list)
    rotary_dim: int = 0

    def __post_init__(self) -> None:
        self.layer_types = [
            "full_attention" if (i + 1) % self.full_attention_interval == 0 else "linear_attention"
            for i in range(self.num_layers)
        ]
        self.rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        self._check()

    def _check(self) -> None:
        problems = []
        if self.num_attention_heads % self.num_key_value_heads:
            problems.append(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.linear_num_value_heads % self.linear_num_key_heads:
            problems.append(
                f"linear_num_value_heads ({self.linear_num_value_heads}) must be a multiple of "
                f"linear_num_key_heads ({self.linear_num_key_heads})"
            )
        if self.rotary_dim % 2 or self.rotary_dim > self.head_dim:
            problems.append(f"rotary_dim ({self.rotary_dim}) must be even and at most head_dim ({self.head_dim})")
        if self.delta_backend not in ("auto", "chunked", "recurrent", "fla"):
            problems.append(f"unknown delta_backend {self.delta_backend!r}")
        if self.mtp_concat_order not in ("embed_first", "hidden_first"):
            problems.append(f"unknown mtp_concat_order {self.mtp_concat_order!r}")
        if self.mtp_hidden not in ("pre_norm", "post_norm"):
            problems.append(f"unknown mtp_hidden {self.mtp_hidden!r}")
        if self.num_experts < 0:
            problems.append(f"num_experts ({self.num_experts}) can't be negative")
        elif self.num_experts > 0:
            if not 1 <= self.num_experts_per_tok <= self.num_experts:
                problems.append(f"num_experts_per_tok ({self.num_experts_per_tok}) must be between 1 and "
                                f"num_experts ({self.num_experts})")
            if self.moe_intermediate_size <= 0 or self.shared_expert_intermediate_size <= 0:
                problems.append("moe_intermediate_size and shared_expert_intermediate_size must be above 0 "
                                "when num_experts is")
        if self.router_z_loss_coef < 0:
            problems.append(f"router_z_loss_coef ({self.router_z_loss_coef}) can't be negative")
        if problems:
            raise ValueError("Bad FishConfig:\n  " + "\n  ".join(problems))


def qwen35_08b(**overrides) -> FishConfig:
    """The exact Qwen3.5-0.8B language model. Used for the weight check only."""
    return FishConfig(**overrides)


def scaled(hidden_size: int, num_layers: int, vocab_size: int = 49152, **overrides) -> FishConfig:
    """The Qwen3.5 design at a different width and depth, keeping Qwen's proportions.

    Head sizes stay at 128 (DeltaNet) and 256 (attention). DeltaNet key and value width and
    the attention query width are 2x the model width, query heads outnumber key/value heads
    4 to 1, and the feed-forward is 3.5x the model width.
    """
    attn_heads = max(1, round(2 * hidden_size / 256))
    kv_heads = _nearest_divisor(attn_heads, attn_heads / 4)
    linear_heads = max(1, round(2 * hidden_size / 128))
    settings = dict(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        intermediate_size=int(3.5 * hidden_size),
        num_attention_heads=attn_heads,
        num_key_value_heads=kv_heads,
        linear_num_key_heads=linear_heads,
        linear_num_value_heads=linear_heads,
    )
    settings.update(overrides)
    return FishConfig(**settings)


def fish_s(**overrides) -> FishConfig:
    """First training runs: width 512, 12 layers (SmolLM's 49,152-entry vocabulary)."""
    return scaled(512, 12, **overrides)


def fish_m(**overrides) -> FishConfig:
    """Follow-up runs: width 768, 16 layers."""
    return scaled(768, 16, **overrides)


def fish_l(**overrides) -> FishConfig:
    """Larger dense runs (e.g. G4 96 GB): width 1024, 20 layers (465.4M params, 49,152 vocab)."""
    return scaled(1024, 20, **overrides)


def moe_width(intermediate_size: int) -> int:
    """An expert's width: the dense feed-forward width over 5, rounded to a multiple of 32."""
    return round(intermediate_size / 5 / 32) * 32


def _moe(dense: FishConfig, overrides: dict) -> FishConfig:
    width = moe_width(dense.intermediate_size)
    settings = dict(num_experts=64, num_experts_per_tok=4, moe_intermediate_size=width,
                    shared_expert_intermediate_size=width, router_aux_loss_coef=0.01)
    settings.update(overrides)
    return replace(dense, **settings)


def fish_s_moe(**overrides) -> FishConfig:
    """fish_s with a 64-expert feed-forward in place of the dense one."""
    return _moe(fish_s(), overrides)


def fish_m_moe(**overrides) -> FishConfig:
    """fish_m with a 64-expert feed-forward in place of the dense one."""
    return _moe(fish_m(), overrides)


def saved_config(d: dict) -> dict:
    """A saved config's full settings; fields it predates (the MoE ones) take their defaults."""
    return asdict(FishConfig(**d))


def _nearest_divisor(n: int, target: float) -> int:
    """The divisor of n closest to target; ties go to the larger one."""
    divisors = [d for d in range(1, n + 1) if n % d == 0]
    return min(divisors, key=lambda d: (abs(d - target), -d))


PRESETS = {"qwen35_08b": qwen35_08b, "fish_s": fish_s, "fish_m": fish_m, "fish_l": fish_l,
           "fish_s_moe": fish_s_moe, "fish_m_moe": fish_m_moe}
