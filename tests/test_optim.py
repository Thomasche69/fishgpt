"""Checks for the optimizers and the learning-rate schedule (fishgpt/train/optim.py)."""

import copy

import pytest
import torch

from fishgpt.config import FishConfig
from fishgpt.model import FishGPT
from fishgpt.train.batched_muon import BatchedMuon
from fishgpt.train.optim import build_optimizers, build_schedulers, lr_multiplier, split_parameters, wsd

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
    assert set(groups) == {"muon", "adamw_decay", "adamw_no_decay", "muon_batched"}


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


def test_lr_schedules_constant_and_decay():
    # constant: linear warmup then stays at 1.0 across the plateau (Stage 1 of 2-stage WSD)
    const = [lr_multiplier(s, total_steps=10, warmup_steps=3, decay_steps=2, schedule="constant") for s in range(11)]
    assert const[:3] == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert const[3:] == pytest.approx([1.0] * 8)

    # decay: optional short warmup then linear decay to 0.0 (Stage 2 annealing)
    dec = [lr_multiplier(s, total_steps=10, warmup_steps=2, decay_steps=2, schedule="decay") for s in range(11)]
    assert dec[:2] == pytest.approx([0.5, 1.0])
    assert dec[2] == pytest.approx(1.0)
    assert dec[6] == pytest.approx(0.5)
    assert dec[10] == pytest.approx(0.0)

    # decay with 0 warmup starts straight at 1.0 and ends at 0.0
    dec0 = [lr_multiplier(s, total_steps=4, warmup_steps=0, decay_steps=1, schedule="decay") for s in range(5)]
    assert dec0 == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])

    with pytest.raises(ValueError, match="schedule"):
        lr_multiplier(0, 10, 2, 2, schedule="cosine")


# ---- BatchedMuon and the MoE split (Task 3) ------------------------------------------------

def moe_model(**overrides):
    """A tiny MoE model: 4 layers, 8 experts of width 16, 2 per token."""
    return small_model(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_key_value_heads=1,
                       head_dim=16, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=16,
                       shared_expert_intermediate_size=16, **overrides)


@pytest.mark.parametrize("chunks", [1, 2])
def test_batched_muon_matches_torch_muon_matrix_by_matrix(chunks):
    torch.manual_seed(1)
    experts, rows, cols = 3, 8, 6
    batched = torch.nn.Parameter(torch.randn(experts, rows, cols))
    # The same values as experts * chunks separate 2-D parameters.
    singles = [torch.nn.Parameter(m.clone()) for m in batched.detach().reshape(experts * chunks, rows // chunks, cols)]
    kwargs = dict(lr=0.02, weight_decay=0.1, nesterov=True, adjust_lr_fn="match_rms_adamw")
    mine = BatchedMuon([{"params": [batched], "chunks": chunks}], **kwargs)
    oracle = torch.optim.Muon(singles, **kwargs)
    schedules = [torch.optim.lr_scheduler.LambdaLR(o, lambda i: 1.0 / (i + 1)) for o in (mine, oracle)]
    for _ in range(3):
        grad = torch.randn(experts, rows, cols)
        batched.grad = grad.clone()
        for g, p in zip(grad.reshape(experts * chunks, rows // chunks, cols), singles):
            p.grad = g.clone()
        mine.step()
        oracle.step()
        for s in schedules:
            s.step()
        expected = torch.stack([p.detach() for p in singles]).reshape(experts, rows, cols)
        assert torch.allclose(batched.detach(), expected, atol=1e-6)


def test_batched_muon_matches_torch_muon_on_tall_matrices():
    torch.manual_seed(2)
    tall = torch.nn.Parameter(torch.randn(2, 8, 3))
    singles = [torch.nn.Parameter(m.clone()) for m in tall.detach()]
    mine = BatchedMuon([tall], lr=0.02, adjust_lr_fn="match_rms_adamw")
    oracle = torch.optim.Muon(singles, lr=0.02, adjust_lr_fn="match_rms_adamw")
    for _ in range(2):
        tall.grad = torch.randn_like(tall)
        for g, p in zip(tall.grad, singles):
            p.grad = g.clone()
        mine.step()
        oracle.step()
    assert torch.allclose(tall.detach(), torch.stack([p.detach() for p in singles]), atol=1e-6)


@pytest.mark.parametrize("shape, chunks", [((6, 8), 1), ((2, 7, 4), 2)])
def test_batched_muon_refuses_what_it_cant_split(shape, chunks):
    with pytest.raises(ValueError):
        BatchedMuon([{"params": [torch.nn.Parameter(torch.randn(*shape))], "chunks": chunks}])


def test_batched_muon_chunks_survive_a_state_dict_round_trip():
    torch.manual_seed(3)
    values = torch.randn(3, 8, 6)

    def fresh():
        p = torch.nn.Parameter(values.clone())
        return p, BatchedMuon([{"params": [p], "chunks": 2}], lr=0.02)

    p1, opt1 = fresh()
    for _ in range(2):
        p1.grad = torch.randn_like(p1)
        opt1.step()
    p2, opt2 = fresh()
    p2.data.copy_(p1.data)
    opt2.load_state_dict(copy.deepcopy(opt1.state_dict()))  # a checkpoint is a copy, not shared buffers
    assert opt2.param_groups[0]["chunks"] == 2
    for _ in range(2):
        grad = torch.randn_like(p1)
        p1.grad, p2.grad = grad.clone(), grad.clone()
        opt1.step()
        opt2.step()
        assert torch.equal(p1, p2)


def test_moe_parameters_go_to_the_right_optimizers():
    model = moe_model()
    groups = split_parameters(model)
    names = {id(p): n for n, p in model.named_parameters()}
    in_group = {k: {names[id(p)] for p in v} for k, v in groups.items()}
    layers = [f"layers.{i}" for i in range(4)]  # MTP uses a dense SwiGLU, never MoE experts
    assert in_group["muon_batched"] == {f"{l}.mlp.experts.{w}" for l in layers for w in ("gate_up_proj", "down_proj")}
    assert {f"{l}.mlp.gate.weight" for l in layers} <= in_group["adamw_decay"]
    assert {f"{l}.mlp.shared_expert_gate.weight" for l in layers} <= in_group["adamw_decay"]
    assert {f"{l}.mlp.shared_expert.{w}.weight" for l in layers
            for w in ("gate_proj", "up_proj", "down_proj")} <= in_group["muon"]
    assert {f"mtp.layers.0.mlp.{w}.weight" for w in ("gate_proj", "up_proj", "down_proj")} <= in_group["muon"]
    everything = [n for v in in_group.values() for n in v]
    assert sorted(everything) == sorted(names.values())  # each parameter exactly once


def test_dense_models_keep_two_optimizers():
    assert len(build_optimizers(small_model(), 1e-3)) == 2
    assert split_parameters(small_model())["muon_batched"] == []
    moe = moe_model()
    opts = build_optimizers(moe, 1e-3, weight_decay=WD)
    assert len(opts) == 3 and isinstance(opts[2], BatchedMuon)
    assert [g["chunks"] for g in opts[2].param_groups] == [2, 1]
    assert all(g["lr"] == 1e-3 and g["weight_decay"] == WD for g in opts[2].param_groups)
    assert all(p.shape[1] == 2 * 16 for p in opts[2].param_groups[0]["params"])


def test_schedulers_work_with_three_optimizers():
    model = moe_model()
    optimizers = build_optimizers(model, lr=LR, weight_decay=WD)
    schedulers = build_schedulers(optimizers, total_steps=6, warmup_steps=2, decay_steps=2)
    assert len(schedulers) == 3
    for _ in range(6):
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        for opt in optimizers:
            opt.step()
        for s in schedulers:
            s.step()
    assert all(g["lr"] == 0.0 for opt in optimizers for g in opt.param_groups)


def test_lr_schedules_constant_and_decay():
    # constant: linear warmup then stays at 1.0 across the plateau (Stage 1 of 2-stage WSD)
    const = [lr_multiplier(s, total_steps=10, warmup_steps=3, decay_steps=2, schedule="constant") for s in range(11)]
    assert const[:3] == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert const[3:] == pytest.approx([1.0] * 8)

    # decay: optional short warmup then linear decay to 0.0 (Stage 2 annealing)
    dec = [lr_multiplier(s, total_steps=10, warmup_steps=2, decay_steps=2, schedule="decay") for s in range(11)]
    assert dec[:2] == pytest.approx([0.5, 1.0])
    assert dec[2] == pytest.approx(1.0)
    assert dec[6] == pytest.approx(0.5)
    assert dec[10] == pytest.approx(0.0)

    # decay with 0 warmup starts straight at 1.0 and ends at 0.0
    dec0 = [lr_multiplier(s, total_steps=4, warmup_steps=0, decay_steps=1, schedule="decay") for s in range(5)]
    assert dec0 == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])

    with pytest.raises(ValueError, match="schedule"):
        lr_multiplier(0, 10, 2, 2, schedule="cosine")
