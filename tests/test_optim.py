"""Checks for the optimizers and the learning-rate schedule (fishgpt/train/optim.py)."""

import pytest
import torch

from fishgpt.config import FishConfig
from fishgpt.model import FishGPT
from fishgpt.train.optim import build_optimizers, build_schedulers, split_parameters, wsd

LR, WD = 0.01, 0.1


def small_model(**overrides):
    settings = dict(
        vocab_size=97,
        hidden_size=64,
        num_layers=4,  # 3 DeltaNet layers and 1 attention layer
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        chunk_size=8,
    )
    settings.update(overrides)
    torch.manual_seed(0)
    return FishGPT(FishConfig(**settings))


def group_of(model, optimizers):
    """Name -> (optimizer class name, that group's weight decay), for every parameter."""
    names = {id(p): name for name, p in model.named_parameters()}
    found = {}
    for opt in optimizers:
        for group in opt.param_groups:
            for p in group["params"]:
                assert names[id(p)] not in found, f"{names[id(p)]} is in two groups"
                found[names[id(p)]] = (type(opt).__name__, group["weight_decay"])
    return found


def test_every_parameter_is_trained_by_exactly_one_optimizer():
    model = small_model()
    found = group_of(model, build_optimizers(model, lr=LR, weight_decay=WD))
    assert set(found) == {name for name, _ in model.named_parameters()}


def test_the_embedding_is_trained_by_adamw_not_muon():
    # It is also the output layer (tied), and Muon is for hidden matrices only.
    model = small_model()
    found = group_of(model, build_optimizers(model, lr=LR, weight_decay=WD))
    assert found["embed_tokens.weight"] == ("AdamW", WD)


def test_an_untied_output_layer_is_trained_by_adamw_too():
    model = small_model(tie_word_embeddings=False)
    found = group_of(model, build_optimizers(model, lr=LR, weight_decay=WD))
    assert found["lm_head.weight"] == ("AdamW", WD)


def test_muon_trains_the_hidden_matrices():
    model = small_model()
    found = group_of(model, build_optimizers(model, lr=LR, weight_decay=WD))
    for name, (opt, decay) in found.items():
        hidden = name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
                                "in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight",
                                "gate_proj.weight", "up_proj.weight", "down_proj.weight", "mtp.fc.weight"))
        if hidden:
            assert (opt, decay) == ("Muon", WD), name
        elif name.endswith(("in_proj_a.weight", "in_proj_b.weight", "conv1d.weight")):
            assert (opt, decay) == ("AdamW", WD), name  # per-head gates and the short conv


def test_norms_and_deltanet_decay_rates_get_no_weight_decay():
    model = small_model()
    found = group_of(model, build_optimizers(model, lr=LR, weight_decay=WD))
    flat = [name for name, p in model.named_parameters() if p.ndim < 2]
    assert any(n.endswith("A_log") for n in flat) and any(n.endswith("dt_bias") for n in flat)
    assert any(n.endswith("linear_attn.norm.weight") for n in flat)  # GatedRMSNorm, starts at 1
    for name in flat:
        assert found[name] == ("AdamW", 0.0), name


def test_one_step_with_zero_gradients_applies_exactly_the_weight_decay():
    # With no gradient, Muon and AdamW both leave only their decoupled weight decay:
    # decayed weights shrink by (1 - lr * wd), and the rest stay exactly where they were.
    model = small_model()
    optimizers = build_optimizers(model, lr=LR, weight_decay=WD)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    for opt in optimizers:
        opt.step()
    for name, p in model.named_parameters():
        factor = 1.0 if p.ndim < 2 else 1 - LR * WD
        torch.testing.assert_close(p.detach(), before[name] * factor, msg=name)


def test_one_real_step_moves_every_parameter():
    model = small_model()
    optimizers = build_optimizers(model, lr=LR, weight_decay=WD)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    tokens = torch.randint(0, 97, (2, 24))
    loss, _ = model.loss(tokens, mtp_weight=0.3)
    loss.backward()
    for opt in optimizers:
        opt.step()
    for name, p in model.named_parameters():
        assert not torch.equal(p.detach(), before[name]), f"{name} did not move"


def test_adamw_uses_the_usual_llm_betas():
    model = small_model()
    _, adamw = build_optimizers(model, lr=LR, weight_decay=WD)
    assert adamw.defaults["betas"] == (0.9, 0.95)


def test_split_parameters_names_its_groups():
    groups = split_parameters(small_model())
    assert set(groups) == {"muon", "adamw_decay", "adamw_no_decay"}


def test_schedule_warms_up_holds_then_decays_to_zero():
    f = [wsd(step, total_steps=100, warmup_steps=10, decay_steps=20) for step in range(101)]
    assert f[0] == pytest.approx(0.1) and f[9] == pytest.approx(1.0)  # warmup never starts at 0
    assert all(x == 1.0 for x in f[10:81])
    assert f[99] == pytest.approx(0.05) and f[100] == 0.0
    assert all(a >= b for a, b in zip(f[80:], f[81:]))  # the decay only goes down


def test_schedule_without_warmup_starts_at_full_rate():
    assert wsd(0, total_steps=10, warmup_steps=0, decay_steps=5) == 1.0


@pytest.mark.parametrize("warmup, decay", [(60, 50), (-1, 10), (10, 0)])
def test_schedule_rejects_impossible_lengths(warmup, decay):
    with pytest.raises(ValueError):
        wsd(0, total_steps=100, warmup_steps=warmup, decay_steps=decay)


def test_schedulers_move_both_optimizers_once_per_optimizer_step():
    # total_steps counts optimizer steps: after all of them, both learning rates are 0.
    model = small_model()
    optimizers = build_optimizers(model, lr=LR, weight_decay=WD)
    schedulers = build_schedulers(optimizers, total_steps=10, warmup_steps=2, decay_steps=4)
    rates = []
    for _ in range(10):
        rates.append([g["lr"] for opt in optimizers for g in opt.param_groups])
        for opt in optimizers:
            opt.step()
        for s in schedulers:
            s.step()
    expected = [LR * wsd(step, 10, 2, 4) for step in range(10)]
    for step, row in enumerate(rates):
        assert row == pytest.approx([expected[step]] * len(row)), step
    assert all(g["lr"] == 0.0 for opt in optimizers for g in opt.param_groups)
