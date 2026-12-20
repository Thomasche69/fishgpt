"""Checks that don't need Qwen's weights: sizes, caches on a tiny random model, and check 6
(the model can learn: it memorizes one small batch).
"""

import pytest
import torch

from fishgpt.cache import FishCache
from fishgpt.config import FishConfig, fish_l, fish_m, fish_s, qwen35_08b
from fishgpt.generate import generate
from fishgpt.model import FishGPT, describe


def tiny_config(**overrides):
    settings = dict(
        vocab_size=97,
        hidden_size=64,
        num_layers=4,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,  # more value heads than key heads, like Qwen3.5-4B
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        chunk_size=8,  # short chunks so short test sequences cross chunk boundaries
    )
    settings.update(overrides)
    return FishConfig(**settings)


def tiny_model(seed=0, **overrides):
    torch.manual_seed(seed)
    model = FishGPT(tiny_config(**overrides)).double().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:  # norms start at exactly 0 or 1; move them so the test means something
                p.add_(torch.randn_like(p) * 0.2)
            if name.endswith("A_log"):  # forget slowly, so the memory carries real weight
                p.copy_(torch.empty_like(p).uniform_(0.01, 0.3).log())
    return model


def test_cache_test_would_notice_a_broken_memory():
    """Guard for the test below: wiping the DeltaNet memory must change the logits a lot."""
    model = tiny_model()
    ids = torch.randint(0, 97, (2, 40), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        full = model(ids).logits
        cache = FishCache(model.config.num_layers)
        first = model(ids[:, :20], cache=cache).logits
        for entry in cache.layers:
            if entry is not None and "state" in entry:
                entry["state"].zero_()
        rest = torch.cat([model(ids[:, t : t + 1], cache=cache).logits for t in range(20, 40)], dim=1)
    err = (torch.cat([first, rest], dim=1) - full).abs().max().item()
    print(f"\n  with the memory wiped mid-text: max diff {err:.1e}")
    assert err > 1e-2


def test_preset_sizes():
    sizes = {}
    for name, make in [("qwen35_08b", qwen35_08b), ("fish_s", fish_s), ("fish_m", fish_m), ("fish_l", fish_l)]:
        with torch.device("meta"):
            model = FishGPT(make())
        sizes[name] = model.num_params(include_mtp=False)
        print(f"\n  {name:<11} {describe(model)}")
    assert round(sizes["qwen35_08b"] / 1e5) == 7524  # 752.4M, the checkpoint's language model
    assert round(sizes["fish_l"] / 1e5) == 4654  # 465.4M (1024 width, 20 layers, 49,152 vocab)


def test_depthwise_conv_matches_pytorch():
    import torch.nn.functional as F

    from fishgpt.layers import causal_depthwise_conv

    x = torch.randn(2, 48, 3 + 37, dtype=torch.float64)
    w = torch.randn(48, 1, 4, dtype=torch.float64)
    err = (causal_depthwise_conv(x, w) - F.conv1d(x, w, groups=48)).abs().max().item()
    assert err < 1e-12


def test_bad_config_is_refused():
    with pytest.raises(ValueError, match="multiple of"):
        FishConfig(num_attention_heads=6, num_key_value_heads=4)


@pytest.mark.parametrize("splits", [[5, 9], [1, 1, 1, 30], [17]])
def test_cache_matches_full_forward(splits):
    model = tiny_model()
    ids = torch.randint(0, 97, (2, 40), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        full = model(ids).logits
        cache = FishCache(model.config.num_layers)
        bounds = [0] + list(torch.tensor(splits).cumsum(0).tolist())
        pieces = [model(ids[:, a:b], cache=cache).logits for a, b in zip(bounds, bounds[1:])]
        pieces += [model(ids[:, t : t + 1], cache=cache).logits for t in range(bounds[-1], ids.shape[1])]
    err = (torch.cat(pieces, dim=1) - full).abs().max().item()
    print(f"\n  pieces {splits} then one at a time: max diff {err:.1e}")
    assert err < 1e-10


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_no_peeking_at_later_tokens(device):
    """Changing a token must not change any prediction before it (main head or MTP)."""
    model = tiny_model().float().to(device)
    ids = torch.randint(0, 97, (1, 40), generator=torch.Generator().manual_seed(4)).to(device)
    changed = ids.clone()
    changed[0, 25] = (ids[0, 25] + 1) % 97
    with torch.no_grad():
        a, b = model(ids, return_mtp=True), model(changed, return_mtp=True)
    assert (a.logits[0, :25] - b.logits[0, :25]).abs().max().item() == 0
    assert (a.mtp_logits[0, :24] - b.mtp_logits[0, :24]).abs().max().item() == 0
    assert (a.logits[0, 25:] - b.logits[0, 25:]).abs().max().item() > 0


def test_chunked_loss_matches_plain_loss():
    """The memory-saving loss gives the same value and the same gradients as the plain one."""
    import torch.nn.functional as F

    ids = torch.randint(0, 97, (3, 30), generator=torch.Generator().manual_seed(5))
    model = tiny_model()
    loss, parts = model.loss(ids, mtp_weight=0.3, chunk_tokens=7)  # 7 doesn't divide the 87 tokens
    grads = torch.autograd.grad(loss, list(model.parameters()))

    out = model(ids, return_mtp=True)
    main = F.cross_entropy(out.logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
    mtp = F.cross_entropy(out.mtp_logits[:, :-1].flatten(0, 1), ids[:, 2:].flatten())
    plain = main + 0.3 * mtp
    plain_grads = torch.autograd.grad(plain, list(model.parameters()))

    assert abs(parts["main"].item() - main.item()) < 1e-12 and abs(parts["mtp"].item() - mtp.item()) < 1e-12
    worst = max((a - b).abs().max().item() for a, b in zip(grads, plain_grads))
    print(f"\n  loss diff {abs(loss.item() - plain.item()):.1e}, worst gradient diff {worst:.1e}")
    assert worst < 1e-12


def test_backends_agree_inside_the_model():
    ids = torch.randint(0, 97, (1, 30), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        chunked = tiny_model(delta_backend="chunked")(ids).logits
        recurrent = tiny_model(delta_backend="recurrent")(ids).logits
    assert (chunked - recurrent).abs().max().item() < 1e-10


def test_generate_runs_and_is_deterministic():
    model = tiny_model()
    ids = torch.randint(0, 97, (2, 5), generator=torch.Generator().manual_seed(3))
    a = generate(model, ids, max_new_tokens=12)
    b = generate(model, ids, max_new_tokens=12)
    assert a.shape == (2, 17) and torch.equal(a, b)
    sample = lambda **kw: generate(model, ids, 12, temperature=1.0, generator=torch.Generator().manual_seed(0), **kw)
    assert sample(top_k=10).shape == (2, 17)
    assert torch.equal(sample(top_k=10, top_p=0.9), sample(top_k=10, top_p=0.9))  # same seed, same text
    assert torch.equal(sample(top_p=1e-9), a)  # keeping only the most likely token is greedy


def test_top_p_matches_transformers():
    """Same rule as Hugging Face's TopPLogitsWarper, on random scores of varied sharpness."""
    from transformers.generation.logits_process import TopPLogitsWarper

    from fishgpt.generate import top_p_filter

    scores = torch.randn(8, 1000, generator=torch.Generator().manual_seed(6))
    scores = scores * torch.linspace(0.5, 8, 8)[:, None]  # row 0 nearly flat, row 7 very peaked
    for p in (0.1, 0.5, 0.9, 0.99):
        ours = top_p_filter(scores, p)
        theirs = TopPLogitsWarper(p)(None, scores.clone())
        assert torch.equal(ours.isinf(), theirs.isinf())
        print(f"\n  top_p {p}: tokens kept per row, flat to peaked: {ours.isfinite().sum(-1).tolist()}")


def test_top_p_adapts_to_confidence():
    from fishgpt.generate import top_p_filter

    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05], [0.26, 0.25, 0.25, 0.24]])
    kept = top_p_filter(probs.log(), 0.7).isfinite()
    assert kept.tolist() == [[True, True, False, False], [True, True, True, False]]  # 0.5+0.3 vs 0.26+0.25+0.25
    assert top_p_filter(probs.log(), 1e-9).isfinite().sum(-1).tolist() == [1, 1]  # the top token always stays
    assert top_p_filter(probs.log(), 1.0).isfinite().all()


@pytest.mark.parametrize("p", [0.0, -0.1, 1.5])
def test_bad_top_p_is_refused(p):
    model = tiny_model()
    with pytest.raises(ValueError, match="top_p"):
        generate(model, torch.zeros(1, 3, dtype=torch.long), 2, temperature=1.0, top_p=p)


@pytest.mark.slow
def test_fish_s_memorizes_one_batch():
    """Check 6: fish_s overfits a fixed batch, and every parameter gets a nonzero gradient."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    model = FishGPT(fish_s()).to(device).train()
    ids = torch.randint(0, model.config.vocab_size, (2, 128), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

    loss, parts = model.loss(ids, mtp_weight=0.3)
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().max().item() == 0]
    assert not no_grad, f"parameters with no gradient: {no_grad}"
    opt.step()
    opt.zero_grad()

    history = [parts["main"].item()]
    for step in range(1, 301):
        loss, parts = model.loss(ids, mtp_weight=0.3)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        history.append(parts["main"].item())
        if step % 50 == 0:
            print(f"\n  step {step:3d}: next-token loss {parts['main'].item():.3f}, MTP loss {parts['mtp'].item():.3f}")
        if parts["main"].item() < 0.05 and parts["mtp"].item() < 0.05:
            break
    print(f"  started at {history[0]:.2f} (chance: ln(49152) = 10.80), ended at {history[-1]:.3f} after {len(history) - 1} steps on {device}")
    assert history[-1] < 0.1


# ---- the chat stage's masked loss ------------------------------------------------------------


def _masked_ce(logits, targets, keep):
    """Mean cross-entropy over the kept positions only, computed the plain way."""
    return torch.nn.functional.cross_entropy(logits[keep], targets[keep])


def test_loss_with_an_all_ones_mask_is_the_plain_loss():
    model = tiny_model()
    ids = torch.randint(0, 97, (2, 20))
    plain, _ = model.loss(ids, mtp_weight=0.3)
    masked, _ = model.loss(ids, mtp_weight=0.3, loss_mask=torch.ones_like(ids, dtype=torch.bool))
    torch.testing.assert_close(masked, plain)


def test_masked_loss_counts_only_the_marked_tokens():
    model = tiny_model()
    ids = torch.randint(0, 97, (2, 20))
    mask = torch.rand(2, 20) > 0.5
    _, parts = model.loss(ids, mtp_weight=0.3, loss_mask=mask, chunk_tokens=7)  # chunks that split rows
    out = model(ids, return_mtp=True)
    main = _masked_ce(out.logits[:, :-1], ids[:, 1:], mask[:, 1:])
    mtp = _masked_ce(out.mtp_logits[:, :-1], ids[:, 2:], mask[:, 2:])  # token t+2 is the target
    torch.testing.assert_close(parts["main"], main)
    torch.testing.assert_close(parts["mtp"], mtp)


def test_a_mask_with_nothing_marked_gives_zero_not_nan():
    model = tiny_model()
    ids = torch.randint(0, 97, (1, 12))
    loss, _ = model.loss(ids, mtp_weight=0.3, loss_mask=torch.zeros_like(ids, dtype=torch.bool))
    assert loss.item() == 0.0
