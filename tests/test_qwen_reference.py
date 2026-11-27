"""Checks 2-5: our model, loaded with Qwen3.5-0.8B's real weights, behaves exactly like
Hugging Face's implementation (fp32, CPU). Downloads about 1.75 GB the first time.
"""

import itertools

import pytest
import torch
import torch.nn.functional as F

from conftest import MTP_TEXTS, PARAGRAPH, PROMPTS
from fishgpt.cache import FishCache
from fishgpt.generate import generate

pytestmark = pytest.mark.slow

NEAR_TIE = 1e-4  # a different top token is accepted only where the reference's top two are this close


def top2_gap(logits):
    top = logits.topk(2, dim=-1).values
    return top[..., 0] - top[..., 1]


def check_top_tokens(ours_logits, ref_logits, label):
    """Same top token everywhere, except at reported near-ties."""
    differ = ours_logits.argmax(-1) != ref_logits.argmax(-1)
    gaps = top2_gap(ref_logits)
    for pos in differ.nonzero().tolist():
        gap = gaps[tuple(pos)].item()
        print(f"\n  {label}: top token differs at {pos}, reference's top-two gap {gap:.1e}")
        assert gap < NEAR_TIE, f"{label}: top token differs at {pos} with a clear gap {gap:.2e}"


@torch.no_grad()
def test_matches_reference_layer_by_layer(ours, reference, tokenizer):
    """Check 2: every layer's output and the final logits agree to float32 rounding."""
    ref_layers = reference.model.layers
    worst = [0.0] * len(ours.layers)
    for text in PROMPTS + [PARAGRAPH]:
        ids = tokenizer(text, return_tensors="pt").input_ids
        caught = {"ours": [], "ref": []}
        # Hooks on the layers, not output_hidden_states: transformers replaces the last
        # entry of that with the output *after* the final norm.
        hooks = [l.register_forward_hook(lambda m, i, o: caught["ours"].append(o)) for l in ours.layers]
        hooks += [l.register_forward_hook(lambda m, i, o: caught["ref"].append(o)) for l in ref_layers]
        try:
            ours_logits = ours(ids).logits
            ref_logits = reference(input_ids=ids).logits
        finally:
            for h in hooks:
                h.remove()
        for i, (a, b) in enumerate(zip(caught["ours"], caught["ref"])):
            rel = ((a - b).abs().max() / b.abs().max()).item()
            worst[i] = max(worst[i], rel)
            assert rel < 1e-4, f"layer {i} differs: relative {rel:.2e}"
        rel = ((ours_logits - ref_logits).abs().max() / ref_logits.abs().max()).item()
        print(f"\n  {ids.shape[1]:>3} tokens: logits relative max diff {rel:.1e}")
        assert rel < 1e-4
        check_top_tokens(ours_logits, ref_logits, f"{ids.shape[1]}-token prompt")
    print("\n  worst relative difference per layer: " + " ".join(f"{w:.0e}" for w in worst))


@torch.no_grad()
def test_greedy_generation_matches_reference(ours, reference, tokenizer, fast_reference_conv):
    """Check 3: 50 greedy tokens per prompt, identical to transformers' generate()."""
    for text in PROMPTS:
        ids = tokenizer(text, return_tensors="pt").input_ids
        mine = generate(ours, ids, max_new_tokens=50, eos_token_id=tokenizer.eos_token_id)[0, ids.shape[1] :]
        ref = reference.generate(
            ids,
            do_sample=False,
            max_new_tokens=50,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
        theirs = ref.sequences[0, ids.shape[1] :]
        n = min(len(mine), len(theirs))
        diverge = next((i for i in range(n) if mine[i] != theirs[i]), None)
        print(f"\n  {text[:40]!r}... -> {tokenizer.decode(theirs)!r}")
        if diverge is None:
            assert len(mine) == len(theirs)
            continue
        gap = top2_gap(ref.scores[diverge][0]).item()
        print(f"  diverges at new token {diverge}; reference's top-two gap there {gap:.1e}")
        assert gap < NEAR_TIE, f"generation diverges at token {diverge} with a clear gap {gap:.2e}"


@torch.no_grad()
def test_cached_decoding_matches_full_forward(ours, tokenizer):
    """Check 4: reading a text in pieces with the cache gives the same logits as all at once."""
    ids = tokenizer(PARAGRAPH, return_tensors="pt").input_ids
    full = ours(ids).logits
    cache = FishCache(ours.config.num_layers)
    pieces = [ours(ids[:, :50], cache=cache).logits, ours(ids[:, 50:90], cache=cache).logits]
    pieces += [ours(ids[:, t : t + 1], cache=cache).logits for t in range(90, ids.shape[1])]
    stepwise = torch.cat(pieces, dim=1)
    rel = ((stepwise - full).abs().max() / full.abs().max()).item()
    print(f"\n  {ids.shape[1]} tokens as 50 + 40 + one at a time: relative max diff {rel:.1e}")
    assert rel < 1e-4
    check_top_tokens(stepwise, full, "cached decoding")


@torch.no_grad()
def test_mtp_wiring(ours, tokenizer):
    """Check 5: find how Qwen's MTP layer is wired (no reference code exists).

    Three unknowns, eight combinations: the concatenation order, whether MTP reads the main
    model's hidden state before or after the final norm, and whether MTP's own norms are
    zero-centred (scale 1 + w, like every other norm in Qwen3.5) or plain (scale w). The
    right combination predicts the token after next far better than the rest.
    """
    batches = [tokenizer(t, return_tensors="pt").input_ids for t in MTP_TEXTS]
    cfg = ours.config
    chosen = (cfg.mtp_concat_order, cfg.mtp_hidden, "zero_centred")
    mtp_norms = [m for name, m in ours.mtp.named_modules() if name.endswith("norm") or "layernorm" in name]

    def mtp_loss():
        total, count = 0.0, 0
        for ids in batches:
            out = ours(ids, return_mtp=True)
            total += F.cross_entropy(out.mtp_logits[0, :-1], ids[0, 2:], reduction="sum").item()
            count += ids.shape[1] - 2
        return total / count

    losses = {}
    try:
        for order, hidden, style in itertools.product(
            ["embed_first", "hidden_first"], ["pre_norm", "post_norm"], ["zero_centred", "plain"]
        ):
            cfg.mtp_concat_order, cfg.mtp_hidden = order, hidden
            shift = -1.0 if style == "plain" else 0.0  # a plain norm with weight w = zero-centred with w - 1
            for norm in mtp_norms:
                norm.weight.add_(shift)
            try:
                losses[(order, hidden, style)] = mtp_loss()
            finally:
                for norm in mtp_norms:
                    norm.weight.sub_(shift)
    finally:
        cfg.mtp_concat_order, cfg.mtp_hidden = chosen[:2]

    print(f"\n  MTP loss for the token after next, over {len(batches)} texts (chance: ln(248320) = 12.42):")
    for combo, loss in sorted(losses.items(), key=lambda kv: kv[1]):
        print(f"  {combo[0]:<12} {combo[1]:<9} {combo[2]:<12}: {loss:.2f}" + ("   <- our code" if combo == chosen else ""))
    best = min(losses, key=losses.get)
    assert best == chosen, f"our wiring {chosen} isn't the best; {best} is"
    assert losses[best] < 4.0
    # Each of the three choices must win clearly with the other two held fixed.
    for axis, other in enumerate(["hidden_first", "pre_norm", "plain"]):
        flipped = tuple(other if i == axis else c for i, c in enumerate(chosen))
        assert losses[flipped] - losses[chosen] > 0.3, f"{chosen[axis]} doesn't clearly beat {other}"
