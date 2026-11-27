"""Check 1: the chunked gated delta rule matches the token-by-token definition."""

import pytest
import torch

from fishgpt.kernels.gated_delta import chunk_gated_delta_rule, recurrent_gated_delta_rule


def random_inputs(batch, time, key_heads, value_heads, key_dim, value_dim, dtype=torch.float64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, time, key_heads, key_dim, generator=gen, dtype=dtype)
    k = torch.randn(batch, time, key_heads, key_dim, generator=gen, dtype=dtype)
    v = torch.randn(batch, time, value_heads, value_dim, generator=gen, dtype=dtype)
    # Forgetting rates spread from almost none to almost total, like a trained layer.
    g = -torch.rand(batch, time, value_heads, generator=gen, dtype=dtype) * 3
    beta = torch.rand(batch, time, value_heads, generator=gen, dtype=dtype)
    return q, k, v, g, beta


@pytest.mark.parametrize("time", [1, 63, 64, 65, 200])
@pytest.mark.parametrize("heads", [(2, 2), (2, 4)])  # (key heads, value heads)
def test_chunked_matches_recurrent(time, heads):
    q, k, v, g, beta = random_inputs(2, time, heads[0], heads[1], 16, 24)
    out_r, state_r = recurrent_gated_delta_rule(q, k, v, g, beta, output_final_state=True)
    out_c, state_c = chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64, output_final_state=True)
    out_err = (out_r - out_c).abs().max().item()
    state_err = (state_r - state_c).abs().max().item()
    print(f"\n  time={time:<4} heads={heads}  max output diff {out_err:.1e}  max state diff {state_err:.1e}")
    assert out_err < 1e-10 and state_err < 1e-10


@pytest.mark.parametrize("split", [1, 30, 64, 100])
def test_state_carries_across_calls(split):
    """Running a sequence in two pieces, passing the memory along, equals one run."""
    q, k, v, g, beta = random_inputs(1, 150, 2, 2, 16, 16, seed=1)
    whole, whole_state = recurrent_gated_delta_rule(q, k, v, g, beta, output_final_state=True)
    for fn in (recurrent_gated_delta_rule, chunk_gated_delta_rule):
        first, state = fn(*(x[:, :split] for x in (q, k, v, g, beta)), output_final_state=True)
        second, final = fn(*(x[:, split:] for x in (q, k, v, g, beta)), initial_state=state, output_final_state=True)
        err = (torch.cat([first, second], dim=1) - whole).abs().max().item()
        state_err = (final - whole_state).abs().max().item()
        print(f"\n  {fn.__name__:<28} split at {split:<4} max diff {err:.1e}  state diff {state_err:.1e}")
        assert err < 1e-10 and state_err < 1e-10


def test_chunked_gradients_match_recurrent():
    q, k, v, g, beta = random_inputs(1, 70, 2, 2, 8, 8, seed=2)
    inputs = [x.clone().requires_grad_() for x in (q, k, v, g, beta)]
    out_r, _ = recurrent_gated_delta_rule(*inputs)
    grads_r = torch.autograd.grad(out_r.square().sum(), inputs)
    inputs = [x.clone().requires_grad_() for x in (q, k, v, g, beta)]
    out_c, _ = chunk_gated_delta_rule(*inputs, chunk_size=32)
    grads_c = torch.autograd.grad(out_c.square().sum(), inputs)
    for name, a, b in zip("q k v g beta".split(), grads_r, grads_c):
        err = (a - b).abs().max().item()
        print(f"\n  gradient of {name:<5} max diff {err:.1e}")
        assert err < 1e-9
