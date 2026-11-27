"""Load Qwen3.5-0.8B's published weights into a FishGPT model.

Used only to prove the model is built correctly: if our code gives the same outputs as
Hugging Face's on Qwen's real weights, every layer is right. Our weight names match Qwen's,
so loading means stripping the `model.language_model.` prefix and skipping the vision
encoder (`model.visual.*`).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .config import FishConfig, qwen35_08b
from .model import FishGPT

REPO = "Qwen/Qwen3.5-0.8B"
_FILES = ["*.json", "*.safetensors", "merges.txt", "vocab.json", "*.jinja"]


def download(repo: str = REPO) -> Path:
    """Fetch the checkpoint (about 1.75 GB, cached after the first time) and return its folder."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, allow_patterns=_FILES))


def config_from_checkpoint(path: Path, **overrides) -> FishConfig:
    """Build our config from Qwen's config.json, refusing settings this code doesn't implement."""
    raw = json.loads((Path(path) / "config.json").read_text())
    text = raw.get("text_config", raw)
    rope = text.get("rope_parameters") or {}
    expected = {
        "attention_bias": False,
        "attn_output_gate": True,
        "hidden_act": "silu",
        "tie_word_embeddings": raw.get("tie_word_embeddings", text.get("tie_word_embeddings")),
    }
    for key, want in expected.items():
        if text.get(key, want) != want:
            raise ValueError(f"checkpoint has {key}={text.get(key)!r}; this code supports only {want!r}")
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"checkpoint uses rope_type {rope.get('rope_type')!r}; only 'default' is implemented")
    cfg = qwen35_08b(
        vocab_size=text["vocab_size"],
        hidden_size=text["hidden_size"],
        num_layers=text["num_hidden_layers"],
        intermediate_size=text["intermediate_size"],
        full_attention_interval=text["full_attention_interval"],
        num_attention_heads=text["num_attention_heads"],
        num_key_value_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        partial_rotary_factor=rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0)),
        rope_theta=rope.get("rope_theta", text.get("rope_theta")),
        linear_num_key_heads=text["linear_num_key_heads"],
        linear_num_value_heads=text["linear_num_value_heads"],
        linear_key_head_dim=text["linear_key_head_dim"],
        linear_value_head_dim=text["linear_value_head_dim"],
        linear_conv_kernel=text["linear_conv_kernel_dim"],
        rms_norm_eps=text["rms_norm_eps"],
        tie_word_embeddings=bool(expected["tie_word_embeddings"]),
        mtp_num_layers=text.get("mtp_num_hidden_layers", 0),
        **overrides,
    )
    if cfg.layer_types != text["layer_types"]:
        raise ValueError("checkpoint's layer pattern differs from every-4th-layer-is-attention")
    return cfg


def read_weights(path: Path) -> dict[str, torch.Tensor]:
    """The checkpoint's tensors, renamed to our names. Vision weights are skipped."""
    weights = {}
    for file in sorted(Path(path).glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as f:
            for name in f.keys():
                if name.startswith("model.visual."):
                    continue
                if name.startswith("model.language_model."):
                    ours = name[len("model.language_model.") :]
                elif name.startswith("mtp."):
                    ours = name
                else:
                    raise KeyError(f"unexpected weight {name!r} in {file.name}")
                weights[ours] = f.get_tensor(name)
    return weights


def load_qwen(path: Path | None = None, dtype=torch.float32, device="cpu", **overrides) -> FishGPT:
    path = Path(path) if path is not None else download()
    cfg = config_from_checkpoint(path, **overrides)
    with torch.device("meta"):
        model = FishGPT(cfg)
    weights = read_weights(path)
    if not cfg.mtp_num_layers:
        weights = {k: v for k, v in weights.items() if not k.startswith("mtp.")}
    missing, unexpected = model.load_state_dict(weights, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"weights don't fit the model.\n  missing: {missing}\n  unexpected: {unexpected}")
    model.rotary = type(model.rotary)(cfg)  # buffers aren't in the checkpoint; rebuild off the meta device
    return model.to(device=device, dtype=dtype).eval()
