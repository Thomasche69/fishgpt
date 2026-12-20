"""The mixture of experts: settings and presets, old configs read as dense, and the MoE block."""

import functools
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from fishgpt.cache import FishCache
from fishgpt.config import PRESETS, FishConfig, fish_m_moe, fish_s, fish_s_moe, saved_config
from fishgpt.layers import SwiGLU
from fishgpt.model import FishGPT, describe
from fishgpt.moe import (SparseMoeBlock, balance_loss, experts_grouped, experts_loop, reference_grouped_mm,
                         route, router_z_loss, use_grouped)

MOE_FIELDS = ("num_experts", "num_experts_per_tok", "moe_intermediate_size",
              "shared_expert_intermediate_size", "router_aux_loss_coef", "router_z_loss_coef")


def test_moe_fields_default_to_dense():
    assert FishConfig().num_experts == 0 and fish_s().num_experts == 0


def test_moe_presets():
    s, m = fish_s_moe(), fish_m_moe()
    assert (s.hidden_size, s.num_layers, s.num_experts, s.num_experts_per_tok) == (512, 12, 64, 4)
    assert (s.moe_intermediate_size, s.shared_expert_intermediate_size) == (352, 352)
    assert (m.hidden_size, m.num_layers, m.moe_intermediate_size, m.shared_expert_intermediate_size) == (768, 16, 544, 544)
    assert s.router_aux_loss_coef == m.router_aux_loss_coef == 0.01
    assert "fish_s_moe" in PRESETS and "fish_m_moe" in PRESETS


@pytest.mark.parametrize("bad", [dict(num_experts=4, num_experts_per_tok=5, moe_intermediate_size=8),
                                 dict(num_experts=4, moe_intermediate_size=0),
                                 dict(num_experts=-1),
                                 dict(router_z_loss_coef=-1e-4)])
def test_bad_moe_settings_are_refused(bad):
    with pytest.raises(ValueError):
        fish_s(**bad)


def test_an_old_saved_config_reads_as_dense():
    old = {k: v for k, v in asdict(fish_s()).items() if k not in MOE_FIELDS}
    assert saved_config(old) == asdict(fish_s())


# ---- the MoE block (Task 2) -----------------------------------------------------------------

def moe_config(**overrides) -> FishConfig:
    """A tiny MoE model: width 32, 4 layers, 8 experts of width 16, 2 per token."""
    settings = dict(vocab_size=97, hidden_size=32, num_layers=4, intermediate_size=64, num_attention_heads=2,
                    num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
                    linear_key_head_dim=16, linear_value_head_dim=16, chunk_size=8, num_experts=8,
                    num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16)
    settings.update(overrides)
    return FishConfig(**settings)


def lively_moe_model(seed=0, **overrides) -> FishGPT:
    """A tiny MoE FishGPT whose experts and routers are big enough to change the output."""
    torch.manual_seed(seed)
    model = FishGPT(moe_config(**overrides)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".mlp." in name:
                p.normal_(0, 0.3)
    return model


def lively_block(seed=0) -> SparseMoeBlock:
    """A width-32 block ("auto") with weights big enough to give outputs of order 1."""
    torch.manual_seed(seed)
    block = SparseMoeBlock(moe_config())
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0, 0.3)
    return block


def routed_inputs(tokens=40, d=32, num_experts=8, k=2, f=16, empty_expert=3, seed=0):
    """Random routed-experts inputs; no token picks `empty_expert` (its router column is -inf)."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(tokens, num_experts, generator=g)
    logits[:, empty_expert] = float("-inf")
    weights, indices = route(logits, k)
    x = torch.randn(tokens, d, generator=g)
    gate_up = torch.randn(num_experts, 2 * f, d, generator=g) / d**0.5
    down = torch.randn(num_experts, d, f, generator=g) / f**0.5
    return x, indices, weights, gate_up, down


def test_block_matches_transformers_qwen35_moe():
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock

    torch.manual_seed(0)
    ours = SparseMoeBlock(moe_config(), implementation="loop")
    with torch.no_grad():
        for p in ours.parameters():
            p.normal_(0, 0.3)  # outputs of order 1, so atol 1e-6 means something
    theirs = Qwen3_5MoeSparseMoeBlock(Qwen3_5MoeTextConfig(
        hidden_size=32, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=16,
        shared_expert_intermediate_size=16, experts_implementation="eager"))  # its plain loop over experts
    theirs.load_state_dict(ours.state_dict())  # strict: the same names and shapes
    x = torch.randn(2, 5, 32, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ours_out, ours_logits = ours(x)
        theirs_out = theirs(x)
        theirs_router_logits, _, theirs_indices = theirs.gate(x.reshape(-1, 32))
    assert ours_out.shape == (2, 5, 32) and ours_logits.shape == (10, 8)
    assert theirs_out.abs().mean() > 0.1
    assert torch.allclose(ours_out, theirs_out, atol=1e-6)
    assert torch.equal(ours_logits, theirs_router_logits)
    assert torch.equal(route(ours_logits, 2)[1], theirs_indices)  # the same experts chosen
    ours.implementation = "auto"  # on the CPU: the loop
    assert torch.equal(ours(x)[0], ours_out)


def test_auto_uses_grouped_mm_only_on_gpus_that_have_it(monkeypatch):
    """grouped_mm needs compute capability 8.0 (A100, L4, H100); a T4 (7.5) must take the loop."""
    cuda = torch.device("cuda", 0)  # only a device name: no CUDA tensor is made
    monkeypatch.setattr(F, "grouped_mm", reference_grouped_mm, raising=False)  # as in torch 2.10+
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))
    assert not use_grouped(cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    assert use_grouped(cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    assert use_grouped(cuda) and use_grouped(torch.device("cuda"))
    assert not use_grouped(torch.device("cpu")) and not use_grouped(torch.device("meta"))


def fake_gpu(monkeypatch, capability):
    """Make torch.cuda report a GPU of this compute capability. The fake breaks the graph if
    torch.compile traces into it, so a compiled caller must take its answer as a constant."""
    def get_device_capability(device=None):
        torch._dynamo.graph_break()
        return capability

    monkeypatch.setattr(torch.cuda, "get_device_capability", get_device_capability)


def record_graphs(graphs: list):
    """A torch.compile backend that keeps each graph it's given and runs it as is."""
    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    return backend


def test_use_grouped_needs_torchs_grouped_mm(monkeypatch):
    fake_gpu(monkeypatch, (9, 0))
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(F, "grouped_mm", reference_grouped_mm, raising=False)
    assert use_grouped(cuda)
    monkeypatch.delattr(F, "grouped_mm", raising=False)  # torch 2.9 has none
    assert not use_grouped(cuda)


def test_experts_grouped_looks_up_grouped_mm_when_called(monkeypatch):
    x, idx, w, gu, dn = routed_inputs()
    calls = []
    monkeypatch.setattr(F, "grouped_mm", lambda a, b, *, offs: calls.append(1) or reference_grouped_mm(a, b, offs=offs),
                        raising=False)
    assert torch.allclose(experts_grouped(x, idx, w, gu, dn), experts_loop(x, idx, w, gu, dn), atol=1e-5)
    assert len(calls) == 2  # gate+up, then down


@pytest.mark.skipif(not hasattr(F, "grouped_mm"), reason="torch.nn.functional.grouped_mm arrived in torch 2.10")
def test_experts_grouped_defaults_to_torchs_grouped_mm():
    x, idx, w, gu, dn = routed_inputs()
    assert torch.allclose(experts_grouped(x, idx, w, gu, dn), experts_loop(x, idx, w, gu, dn), atol=1e-5)


def test_models_work_on_a_torch_without_grouped_mm():
    """Like torch 2.9 (requirements.txt allows it): importing, building and running never touch grouped_mm."""
    script = """
import torch.nn.functional as F
if hasattr(F, "grouped_mm"):
    del F.grouped_mm
import torch
from fishgpt.config import FishConfig
from fishgpt.model import FishGPT
tiny = dict(vocab_size=97, hidden_size=32, num_layers=4, intermediate_size=64, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=16, linear_value_head_dim=16, chunk_size=8)
ids = torch.randint(0, 97, (1, 12))
FishGPT(FishConfig(**tiny)).loss(ids)
FishGPT(FishConfig(**tiny, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=16,
                   shared_expert_intermediate_size=16)).loss(ids)
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).parents[1], capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr[-2000:]


def test_the_capability_check_is_a_constant_to_torch_compile(monkeypatch):
    fake_gpu(monkeypatch, (9, 0))
    graphs = []
    fn = torch.compile(lambda x: x + 1 if use_grouped(torch.device("cuda", 0)) else x - 1, fullgraph=True,
                       backend=record_graphs(graphs))
    assert torch.equal(fn(torch.zeros(2)), torch.ones(2)) and len(graphs) == 1


def test_an_auto_block_compiles_as_one_graph(monkeypatch):
    """On a GPU with grouped_mm, a compiled "auto" block is one graph: the capability check is a
    constant and the grouped path has no host syncs. The CPU stands in for the GPU: "auto" is
    pointed at a faked compute-capability-9.0 device (on a real CPU it takes the loop, which
    reads expert numbers back to the host by design) and grouped_mm is the reference version."""
    import fishgpt.moe as moe

    fake_gpu(monkeypatch, (9, 0))
    real_use_grouped = moe.use_grouped
    monkeypatch.setattr(moe, "use_grouped", lambda device: real_use_grouped(torch.device("cuda", 0)))
    monkeypatch.setattr(F, "grouped_mm", reference_grouped_mm, raising=False)
    block = lively_block()
    x = torch.randn(2, 5, 32, generator=torch.Generator().manual_seed(1))
    graphs = []
    out, logits = torch.compile(block, fullgraph=True, dynamic=False, backend=record_graphs(graphs))(x)
    assert len(graphs) == 1
    block.implementation = "loop"
    want_out, want_logits = block(x)
    assert torch.allclose(out, want_out, atol=1e-5) and torch.equal(logits, want_logits)


def test_the_block_asks_use_grouped_when_auto(monkeypatch):
    import fishgpt.moe as moe

    calls = []
    monkeypatch.setattr(moe, "experts_grouped", lambda *args: calls.append("grouped") or experts_loop(*args))
    block = SparseMoeBlock(moe_config())
    x = torch.randn(1, 4, 32)
    for answer in (True, False):
        monkeypatch.setattr(moe, "use_grouped", lambda device: answer)
        block(x)
    assert calls == ["grouped"]


def test_each_layers_balance_loss_matches_transformers():
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import load_balancing_loss_func

    g = torch.Generator().manual_seed(0)
    logits = [torch.randn(40, 8, generator=g) for _ in range(3)]
    want = torch.stack([load_balancing_loss_func((l,), 8, 2) for l in logits]).mean()
    assert torch.allclose(balance_loss(logits, 2), want)


def test_grouped_bookkeeping_matches_the_loop():
    x, idx, w, gu, dn = routed_inputs()
    assert not (idx == 3).any()
    upstream = torch.randn(40, 32, generator=torch.Generator().manual_seed(1))

    def run(experts):
        leaves = [t.clone().requires_grad_() for t in (x, w, gu, dn)]
        out = experts(leaves[0], idx, *leaves[1:])
        out.backward(upstream)
        return out.detach(), [t.grad for t in leaves]

    want, want_grads = run(experts_loop)
    got, got_grads = run(functools.partial(experts_grouped, mm=reference_grouped_mm))
    assert want.abs().mean() > 0.1
    assert torch.allclose(got, want, atol=1e-5)
    for name, a, b in zip(["x", "weights", "gate_up_proj", "down_proj"], got_grads, want_grads):
        assert torch.allclose(a, b, atol=1e-5), name
    assert got_grads[2][3].abs().max() == 0 and got_grads[3][3].abs().max() == 0  # expert 3 got no tokens


def test_grouped_path_compiles_as_one_graph():
    x, idx, w, gu, dn = routed_inputs()
    fn = torch.compile(functools.partial(experts_grouped, mm=reference_grouped_mm), fullgraph=True, backend="eager")
    assert torch.allclose(fn(x, idx, w, gu, dn), experts_loop(x, idx, w, gu, dn), atol=1e-5)

    # One graph with no tensor whose size depends on the data: bincount or nonzero would make one,
    # and on a GPU each of those reads a value back to the host.
    graphs = []

    def record(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch.compile(functools.partial(experts_grouped, mm=reference_grouped_mm), fullgraph=True, dynamic=False,
                  backend=record)(x, idx, w, gu, dn)
    sizes = [n.meta["example_value"].shape for gm in graphs for n in gm.graph.nodes
             if isinstance(n.meta.get("example_value"), torch.Tensor)]
    assert len(graphs) == 1 and sizes
    assert all(isinstance(s, int) for size in sizes for s in size), sizes


def test_routing_is_an_fp32_softmax_renormalised():
    logits = torch.tensor([[30.0, 0.0, -30.0, 1.0], [0.1, 0.2, 0.3, 0.4]], dtype=torch.bfloat16)
    w, i = route(logits, 2)
    assert not w.isnan().any() and torch.allclose(w.float().sum(-1), torch.ones(2), atol=1e-2)
    assert torch.equal(i, logits.float().softmax(-1).topk(2).indices)
    top = logits.float().softmax(-1).topk(2).values
    assert w.dtype == torch.bfloat16 and i.dtype == torch.int64
    assert torch.equal(w, (top / top.sum(-1, keepdim=True)).to(torch.bfloat16))
    near_tie = torch.tensor([[0.0, 0.001, 0.002, 0.003]], dtype=torch.bfloat16)  # bf16 probabilities: all 0.25
    assert route(near_tie, 2)[1].tolist() == [[3, 2]]  # a softmax in bf16 would pick [0, 1]


def test_moe_model_cached_decoding_matches_full_forward():
    model = lively_moe_model()
    ids = torch.randint(0, 97, (2, 8), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        full = model(ids).logits
        cache = FishCache(model.config.num_layers)
        pieces = [model(ids[:, :3], cache=cache).logits]
        pieces += [model(ids[:, t : t + 1], cache=cache).logits for t in range(3, 8)]
    assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-5)


def test_moe_model_loss_reports_balance_and_expert_counts():
    model = lively_moe_model()
    cfg = model.config
    L, E, k = cfg.num_layers, cfg.num_experts, cfg.num_experts_per_tok
    ids = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(2))
    total, parts = model.loss(ids)
    counts = parts["expert_counts"]
    assert counts.shape == (L, E) and int(counts.sum()) == L * 2 * 16 * k
    assert counts.dtype == torch.int64 and not counts.requires_grad
    assert parts["balance"].ndim == 0 and not parts["balance"].requires_grad
    assert torch.allclose(total, parts["main"] + cfg.router_aux_loss_coef * parts["balance"])
    _, with_mtp = model.loss(ids, mtp_weight=0.3)  # MTP layer is dense SwiGLU, never MoE
    assert with_mtp["expert_counts"].shape == (L, E)
    assert not model.mtp.layers[0].is_moe and isinstance(model.mtp.layers[0].mlp, SwiGLU)


def test_router_z_loss_matches_logsumexp_squared_and_joins_loss():
    logits = [torch.tensor([[1.0, 2.0, -1.0], [0.5, -0.5, 0.0]]), torch.tensor([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0]])]
    expected = sum(torch.logsumexp(l.float(), dim=-1).square().mean() for l in logits) / 2
    assert torch.allclose(router_z_loss(logits), expected)

    model = lively_moe_model(router_z_loss_coef=1e-3)
    ids = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(3))
    total, parts = model.loss(ids)
    assert "z_loss" in parts and parts["z_loss"] > 0 and not parts["z_loss"].requires_grad
    assert torch.allclose(
        total,
        parts["main"] + model.config.router_aux_loss_coef * parts["balance"] + 1e-3 * parts["z_loss"],
    )


def test_preset_parameter_counts():
    for make, total, active in [(fish_s_moe, 476.6e6, 87.3e6), (fish_m_moe, 1430.6e6, 227.4e6)]:
        with torch.device("meta"):
            model = FishGPT(make(mtp_num_layers=0))
        print(f"\n  {describe(model)}")
        assert abs(model.num_params() / total - 1) < 0.005
        assert abs(model.num_active_params() / active - 1) < 0.005
        assert f"({model.num_active_params() / 1e6:.1f}M active per token)" in describe(model)


def test_moe_weights_start_like_other_matrices():
    torch.manual_seed(0)
    model = FishGPT(moe_config())
    blocks = [layer.mlp for layer in model.layers]
    for name in ["gate.weight", "experts.gate_up_proj", "experts.down_proj"]:
        values = torch.cat([block.get_parameter(name).detach().flatten() for block in blocks])
        assert abs(values.std().item() / 0.02 - 1) < 0.1, name


def test_dense_models_are_unchanged():
    from test_chatbot import TINY

    torch.manual_seed(0)
    model = FishGPT(FishConfig(**TINY, mtp_num_layers=0))
    names = [name for name, _ in model.named_parameters()]
    assert not any("experts" in n or n.endswith("mlp.gate.weight") or "shared_expert" in n for n in names)
    assert all(isinstance(layer.mlp, SwiGLU) for layer in model.layers)
    ids = torch.randint(0, TINY["vocab_size"], (1, 12), generator=torch.Generator().manual_seed(0))
    _, parts = model.loss(ids)
    assert set(parts) == {"main"}
    logits = []
    model._trunk(ids, router_logits=logits)
    assert logits == []
    assert model.num_active_params() == model.num_params(include_mtp=False)
    assert "active" not in describe(model)


def test_check_8_logic_passes_on_cpu(capsys):
    from gpu_check import compare_moe

    assert compare_moe("cpu", torch.float32, mm=reference_grouped_mm, tokens=256)
    table = capsys.readouterr().out
    assert "compiled" in table and "empty expert" in table
    assert "model: compiled train step" in table and "3 optimizers" in table and "model: decoding" in table
    assert "<--" not in table


def test_check_8_fails_when_the_model_row_fails(monkeypatch, capsys):
    """The model row counts toward PASS: here no optimizer steps, so no weight moves."""
    import gpu_check

    monkeypatch.setattr(gpu_check, "build_optimizers", lambda model, *args, **kwargs: [])
    assert not gpu_check.compare_moe("cpu", torch.float32, mm=reference_grouped_mm, tokens=256)
    row = next(line for line in capsys.readouterr().out.splitlines() if "model: compiled train step" in line)
    assert "<--" in row


def test_check_8_fails_when_compiling_fails(monkeypatch, capsys):
    import gpu_check

    def no_compiler(*args, **kwargs):
        raise RuntimeError("no compiler here")

    monkeypatch.setattr(torch, "compile", no_compiler)
    assert not gpu_check.compare_moe("cpu", torch.float32, mm=reference_grouped_mm, tokens=256)
    assert capsys.readouterr().out.count("no compiler here") == 2  # the experts row and the model row


def test_check_8_gives_both_paths_the_same_rounded_gradient(monkeypatch):
    """As in check 7: the float32 reference gets the incoming gradient rounded to the low precision
    too, so input rounding isn't counted as kernel error."""
    import gpu_check

    seen = {}

    def watch(name, fn):
        def keep(grad):  # returns None, so the gradient flows on unchanged
            seen.setdefault(name, grad.detach().float().clone())

        def watched(*args, **kwargs):
            out = fn(*args, **kwargs)
            if out.requires_grad:
                out.register_hook(keep)
            return out
        return watched

    monkeypatch.setattr(gpu_check, "experts_loop", watch("loop", experts_loop))
    monkeypatch.setattr(gpu_check, "experts_grouped", watch("grouped", experts_grouped))
    gpu_check.compare_moe("cpu", torch.bfloat16, mm=reference_grouped_mm, tokens=64)
    assert torch.equal(seen["loop"], seen["grouped"])


def test_check_8_fails_when_the_grouped_path_is_wrong():
    from gpu_check import compare_moe

    def broken_mm(a, b, *, offs):
        return reference_grouped_mm(a, b, offs=offs) * 1.5

    assert not compare_moe("cpu", torch.float32, mm=broken_mm, tokens=256)


def test_check_8_without_a_gpu_says_so_and_does_not_raise(monkeypatch, capsys):
    import gpu_check

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    gpu_check.main(["8"])
    assert "No CUDA GPU" in capsys.readouterr().out
