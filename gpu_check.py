"""Checks 7, 8 and 9, for a Colab GPU. Check 7 passed on a T4 (fp16) and an L4 (bf16); on a G4
(RTX PRO 6000 Blackwell, sm_120) or A100 run checks 7, 8 and 9 before starting a big run.

    !pip install -q fla-core==0.6.0 liger-kernel
    !python -u gpu_check.py            # check 7, everything
    !python -u gpu_check.py 2 3        # only kernel comparisons 2 and 3
    !python -u gpu_check.py speed      # only the fish_s speed test
    !python -u gpu_check.py 8          # check 8: mixture-of-experts kernels (A100, L4, G4, H100)
    !python -u gpu_check.py 9          # check 9: Phase A (Liger CE, fla cu_seqlens isolation, dense MTP + z-loss)
    !python -u gpu_check.py g4         # G4 throughput probe (fish_l and fish_m_moe at seq_len=2048)
    !python -u gpu_check.py 7 8 9      # run checks 7, 8 and 9 in order

1. The flash-linear-attention kernel gives the same outputs and gradients as our chunked
   PyTorch version, in the precision this GPU trains in (bf16, or fp16 on a T4).
2. A fish_s forward and backward pass runs, and how many tokens per second it manages with
   each kernel.

Check 8 (needs no fla-core): for a fish_s_moe-sized block of routed experts, the grouped path
(torch's grouped_mm, bf16) gives the same output and gradients as the loop in float32; it also
compiles as one graph, and an expert that gets no tokens gets exactly zero gradient. Then a small
MoE model does what training does: float32 weights under bf16 autocast, the loss compiled as one
graph, backward, one step of all three optimizers; and it decodes a few tokens, as the samples do.

Check 9 (Phase A upgrades):
1. Liger fused linear cross-entropy parity in bf16 (unmasked + IGNORE-masked, eager + compiled)
   against checkpointed chunked_cross_entropy (skipped cleanly if liger-kernel is not installed).
2. fla_gated_delta_rule with packed `cu_seqlens` document boundaries vs chunk_gated_delta_rule
   (output + all 5 gradients, plus exact zero cross-document leak).
3. Full compiled training step with packed `doc_ids`/`cu_seqlens`, dense-FFN MTP, and router
   z-loss on both a small dense and a small MoE model.

It says what it's doing before each step, so if the runtime dies the last line shows where.
"""

import math
import sys
import time

import torch
import torch.nn.functional as F

from fishgpt.config import FishConfig, fish_l, fish_m_moe, fish_s
from fishgpt.generate import generate
from fishgpt.kernels.gated_delta import chunk_gated_delta_rule, fla_available, fla_gated_delta_rule
from fishgpt.layers import (GatedAttention, RotaryEmbedding, _causal_depthwise_conv_btc, _varlen_attend,
                            causal_depthwise_conv, varlen_attn_available)
from fishgpt.model import (IGNORE, FishGPT, chunked_cross_entropy, cu_seqlens_from_doc_ids,
                           doc_ids_from_eos, liger_available, positions_from_doc_ids)
from fishgpt.moe import SparseMoeBlock, experts_grouped, experts_loop, route
from fishgpt.train.loop import autocast
from fishgpt.train.optim import build_optimizers

# (batch, time, key heads, value heads). The 2nd has more value heads than key heads.
COMPARISONS = [(2, 512, 4, 4), (2, 300, 4, 8), (1, 2048, 8, 8)]


def main(args: list[str]) -> None:
    if not torch.cuda.is_available():
        print("No CUDA GPU here. Switch the runtime to a T4 (or L4 / G4) GPU first.")
        return
    run_8 = "8" in args
    run_9 = "9" in args
    run_g4 = "g4" in args
    rest = [a for a in args if a not in ("8", "9", "g4")]
    if "7" in rest:
        rest = [a for a in rest if a != "7"]
        which = [1, 2, 3]
        run_speed = True
    else:
        which = [int(a) for a in rest if a.isdigit()] or ([] if args else [1, 2, 3])
        run_speed = (not args) or ("speed" in rest)

    if which or run_speed:
        name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        print(f"GPU: {name} (compute capability {major}.{minor}), testing in {str(dtype).replace('torch.', '')}")

        verdict = "PASS"
        if not fla_available():
            print("\nflash-linear-attention is not installed: run  !pip install -q fla-core==0.6.0")
            verdict = "FALLBACK"
        elif which:
            try:
                ok = compare_kernels(dtype, [COMPARISONS[i - 1] for i in which])
                verdict = "PASS" if ok else "FAIL"
            except Exception as e:  # installs but won't compile or run on this GPU
                print(f"\nflash-linear-attention installed but failed to run here: {type(e).__name__}: {str(e)[:300]}")
                verdict = "FALLBACK"
            if verdict == "PASS" and dtype == torch.float16:
                verdict = "PARTIAL (fp16 only; training on an A100 uses bf16, so repeat on an L4)"

        if run_speed:
            speed(dtype, use_fla=verdict.startswith(("PASS", "PARTIAL")))
        if which:
            print(f"\nCheck 7 result for comparisons {which}: {verdict}")

    if run_8:
        run_check_8()
    if run_9:
        run_check_9()
    if run_g4:
        run_g4_speed()


def run_check_8() -> None:
    """Check 8 in bf16, which grouped_mm needs (A100, L4 or H100; a T4 can't run it)."""
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    print(f"GPU: {name} (compute capability {major}.{minor}), check 8 in bfloat16")
    try:
        ok = compare_moe("cuda", torch.bfloat16)
    except Exception as e:  # e.g. a torch without F.grouped_mm, or a GPU that can't run it
        print(f"\ngrouped_mm failed to run here: {type(e).__name__}: {str(e)[:300]}")
        ok = False
    print(f"\nCheck 8 result: {'PASS' if ok else 'FAIL'}")


NAMES = ["output", "final memory", "grad q", "grad k", "grad v", "grad g", "grad beta"]


def run_kernel(fn, inputs, state0, grads_in, dtype):
    """Outputs and gradients of one kernel. q, k, v and beta in `dtype`; g always fp32 (as in the model).

    The gradients flowing back are random numbers of ordinary size (as in fla's own tests).
    Backpropagating a mean over millions of elements instead makes every gradient so small
    that float16 rounds it towards zero, which measures the test rather than the kernel.
    """
    leaves = [x.to(torch.float32 if i == 3 else dtype).clone().requires_grad_() for i, x in enumerate(inputs)]
    out, state = fn(*leaves, initial_state=state0, output_final_state=True)
    torch.autograd.backward([out, state], [grads_in[0].to(out.dtype), grads_in[1].to(state.dtype)])
    return [out.float(), state.float()] + [x.grad.float() for x in leaves]


def errors(ref, test):
    """Typical (RMS) and worst-element error, both relative to the reference's size."""
    rms = ((test - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-12)).item()
    worst = ((test - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()
    return rms, worst


def compare_kernels(dtype, comparisons) -> bool:
    """Two questions, kept apart:
    1. Is the fla kernel correct? Run it in float32: it must match ours almost exactly.
    2. Is its low-precision error normal? Run it in `dtype` and judge the typical (RMS) error,
       as fla's own tests do. The worst single element is shown too, for information.
    Both kernels get the same rounded inputs, so input rounding isn't counted as kernel error.
    """
    low = str(dtype).replace("torch.", "")
    print(f"\nKernel agreement, flash-linear-attention vs our chunked PyTorch version (float32 reference):")
    print(f"  {'':<26} {'fla in float32':>16}   {'fla in ' + low + ': typical / worst':>30}")
    rms_limit = 3e-2 if dtype == torch.bfloat16 else 1e-2
    torch.manual_seed(0)
    ok = True
    for batch, time_, key_heads, value_heads in comparisons:
        number = COMPARISONS.index((batch, time_, key_heads, value_heads)) + 1
        print(f"  ... comparison {number}: running ours, then fla in float32, then fla in {low}", flush=True)
        q = torch.randn(batch, time_, key_heads, 128, device="cuda")
        k = torch.randn(batch, time_, key_heads, 128, device="cuda")
        v = torch.randn(batch, time_, value_heads, 128, device="cuda")
        g = -torch.rand(batch, time_, value_heads, device="cuda") * 3
        beta = torch.rand(batch, time_, value_heads, device="cuda")
        state0 = torch.randn(batch, value_heads, 128, 128, device="cuda") * 0.1
        # Round to the low precision once, so every run starts from identical numbers.
        inputs = [x if i == 3 else x.to(dtype).float() for i, x in enumerate((q, k, v, g, beta))]
        grads_in = [torch.randn_like(v).to(dtype).float(), torch.randn_like(state0).to(dtype).float()]

        ref = run_kernel(chunk_gated_delta_rule, inputs, state0, grads_in, torch.float32)
        fla32 = run_kernel(fla_gated_delta_rule, inputs, state0, grads_in, torch.float32)
        fla_low = run_kernel(fla_gated_delta_rule, inputs, state0, grads_in, dtype)
        for name, r, a, b in zip(NAMES, ref, fla32, fla_low):
            rms32, _ = errors(r, a)
            rms_low, worst_low = errors(r, b)
            # On Ampere and newer, Triton does float32 matrix products in TF32 (about 3 significant
            # digits): an L4 gives ~1.5e-3 here, a T4 ~1e-6. A wrong kernel is off by ~1.
            good = rms32 < 5e-3 and rms_low < rms_limit
            ok &= good
            label = f"[{batch}x{time_}, heads {key_heads}/{value_heads}] {name}"
            print(f"  {label:<40} {rms32:>9.1e}        {rms_low:>9.1e} / {worst_low:.1e}" + ("" if good else "   <-- too far"))
    print(f"  (pass: float32 typical error under 5e-3, {low} typical error under {rms_limit:.0e})")
    if torch.cuda.get_device_capability(0)[0] >= 8:
        print("  (on this GPU fla's float32 matrix products run in TF32, hence ~1e-3 rather than ~1e-6)")
    return ok


def compare_moe(device: str, dtype: torch.dtype, mm=None, tokens: int = 4096) -> bool:
    """Check 8: fish_s_moe-sized routed experts (d 512, 64 experts, 4 per token, width 352).
    1. The grouped path in `dtype` against the loop in float32: the output and the gradients of x,
       gate_up_proj and down_proj. Pass: relative RMS error under 2e-2 for each.
    2. The grouped path under torch.compile(fullgraph=True) compiles as one graph and matches eager.
    3. An expert that gets no tokens gets exactly zero gradient in both weights.
    4. A small MoE model trains one compiled step and decodes (check_moe_model).
    `mm=None` means F.grouped_mm; the CPU test passes a stand-in (rows 1-3 only: the model row
    runs the model's own code).
    """
    d, num_experts, k, f = 512, 64, 4, 352
    low = str(dtype).replace("torch.", "")
    limit = 2e-2
    print(f"\nMixture-of-experts kernels, grouped path in {low} vs the loop in float32 "
          f"({tokens} tokens, {num_experts} experts, {k} per token, width {f}):")
    print(f"  {'':<28} {'typical error':>14}")
    gen = torch.Generator(device="cpu").manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(device)

    logits = rand(tokens, num_experts)
    x32, grad_out = rand(tokens, d), rand(tokens, d)
    gate_up32 = rand(num_experts, 2 * f, d) / d**0.5
    down32 = rand(num_experts, d, f) / f**0.5
    # Round to the low precision once, so both paths start from identical numbers (the incoming
    # gradient too, as in check 7: input rounding isn't kernel error).
    x32, grad_out, gate_up32, down32 = (t.to(dtype).float() for t in (x32, grad_out, gate_up32, down32))

    def run(fn, routed, leaf_dtype, **kw):
        """Output and gradients of one implementation, for the given routing (weights, indices)."""
        leaves = [t.to(leaf_dtype).clone().requires_grad_() for t in (x32, gate_up32, down32)]
        out = fn(leaves[0], routed[1], routed[0], leaves[1], leaves[2], **kw)
        out.backward(grad_out.to(out.dtype))
        return [out.detach().float()] + [t.grad.float() for t in leaves], leaves

    ok = True
    print("  ... running the loop in float32, then the grouped path", flush=True)
    routed = route(logits, k)
    ref, _ = run(experts_loop, routed, torch.float32)
    got, _ = run(experts_grouped, routed, dtype, mm=mm)
    for label, r, t in zip(["output", "grad x", "grad gate_up_proj", "grad down_proj"], ref, got):
        rms, _ = errors(r, t)
        good = rms < limit
        ok &= good
        print(f"  {label:<28} {rms:>14.1e}" + ("" if good else "   <-- too far"))

    print("  ... compiling the grouped path as one graph", flush=True)
    try:
        compiled = torch.compile(lambda *a: experts_grouped(*a, mm=mm), fullgraph=True,
                                 backend="inductor" if device == "cuda" else "eager")
        with torch.no_grad():
            args = [x32.to(dtype), routed[1], routed[0], gate_up32.to(dtype), down32.to(dtype)]
            rms, _ = errors(experts_grouped(*args, mm=mm).float(), compiled(*args).float())
        good = rms < limit
        print(f"  {'compiled matches eager':<28} {rms:>14.1e}" + ("" if good else "   <-- too far"))
    except Exception as e:  # a graph break under fullgraph=True lands here
        good = False
        print(f"  {'compiled matches eager':<28} {'failed':>14}   <-- {type(e).__name__}: {str(e)[:200]}")
    ok &= good

    print("  ... routing so expert 0 gets no tokens", flush=True)
    logits[:, 0] = float("-inf")
    _, leaves = run(experts_grouped, route(logits, k), dtype, mm=mm)
    biggest = max(leaves[1].grad[0].abs().max().item(), leaves[2].grad[0].abs().max().item())
    good = biggest == 0
    ok &= good
    print(f"  {'empty expert: gradient':<28} {biggest:>14.1e}" + ("" if good else "   <-- not zero"))
    ok &= check_moe_model(device)
    print(f"  (pass: typical error under {limit:.0e}; compiled output matches; the empty expert's gradient is "
          "exactly 0; the model's compiled step is finite and moves every weight, and it decodes)")
    return bool(ok)


def moe_model_config() -> FishConfig:
    """A small MoE model with fish_s_moe's 64 experts and 4 per token: one DeltaNet layer and one
    attention layer. Its DeltaNet uses the chunked PyTorch kernel, so fla-core (check 7's subject)
    can't decide this MoE check."""
    return FishConfig(vocab_size=1024, hidden_size=128, num_layers=2, full_attention_interval=2, intermediate_size=448,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=64, linear_num_key_heads=2,
                      linear_num_value_heads=2, linear_key_head_dim=64, linear_value_head_dim=64,
                      delta_backend="chunked", mtp_num_layers=0, num_experts=64, num_experts_per_tok=4,
                      moe_intermediate_size=64, shared_expert_intermediate_size=64)


def check_moe_model(device: str) -> bool:
    """Check 8's model row: what an MoE training step and the samples at step 0 run.

    float32 weights under the loop's autocast (bf16 on a GPU); torch.compile(model.loss,
    fullgraph=True), backward, one step of every optimizer build_optimizers makes (Muon, AdamW and
    BatchedMuon); then 4 greedy tokens, each one token sent to 4 experts, so 60 of the 64 groups are
    empty. On a GPU the blocks choose for themselves ("auto": the grouped path from compute
    capability 8.0) and inductor compiles. On the CPU (the test) they are told to take the grouped
    path, which torch's CPU grouped_mm runs, and the eager backend stands in for inductor.
    Pass: a finite loss, 3 optimizers, every weight finite and moved, and 4 new tokens.
    """
    dev = torch.device(device)
    torch.manual_seed(0)
    model = FishGPT(moe_model_config()).to(dev).train()
    if dev.type != "cuda":
        for block in model.modules():
            if isinstance(block, SparseMoeBlock):
                block.implementation = "grouped"
    ids = torch.randint(0, model.config.vocab_size, (2, 128), device=dev)
    print("  ... a small MoE model: compiled loss, backward, one step of each optimizer, then decoding", flush=True)
    label = "model: compiled train step"
    try:
        loss_fn = torch.compile(model.loss, fullgraph=True, backend="inductor" if dev.type == "cuda" else "eager")
        with autocast(dev):
            loss, _ = loss_fn(ids, use_liger=False)
        loss.backward()
        weights = list(model.parameters())
        before = [w.detach().clone() for w in weights]
        optimizers = build_optimizers(model, lr=2e-3, weight_decay=0.1)
        for opt in optimizers:
            opt.step()
        moved = sum(not torch.equal(a, w) for a, w in zip(before, weights))
        finite = math.isfinite(loss.item()) and all(bool(torch.isfinite(w).all()) for w in weights)
        trained = finite and len(optimizers) == 3 and moved == len(weights)
        print(f"  {label:<28} {f'loss {loss.item():.2f}':>14}   {len(optimizers)} optimizers, "
              f"{moved}/{len(weights)} weights moved" + ("" if trained else "   <-- expected a finite loss, "
                                                         "3 optimizers and every weight moved"))
    except Exception as e:  # a graph break under fullgraph=True lands here
        trained = False
        print(f"  {label:<28} {'failed':>14}   <-- {type(e).__name__}: {str(e)[:200]}")

    label = "model: decoding"
    try:
        model.eval()
        with autocast(dev):
            out = generate(model, ids[:1, :8], 4)
        decoded = tuple(out.shape) == (1, 12)
        print(f"  {label:<28} {f'{out.shape[1] - 8} tokens':>14}" + ("" if decoded else "   <-- expected 4"))
    except Exception as e:
        decoded = False
        print(f"  {label:<28} {'failed':>14}   <-- {type(e).__name__}: {str(e)[:200]}")
    return trained and decoded


def speed(dtype, use_fla: bool) -> None:
    """fish_s training steps per second. Tries batch 8 first; on a GPU that's too small, batch 4."""
    print("\nfish_s forward + backward, 1024-token sequences:")
    for backend in (["fla"] if use_fla else []) + ["chunked"]:
        for batch in (8, 4):
            print(f"  ... timing the {backend} kernel at batch {batch}", flush=True)
            try:
                time_steps(dtype, backend, batch)
                break
            except torch.OutOfMemoryError:
                print(f"  {backend:<8} batch {batch}: out of GPU memory")
            finally:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()


def time_steps(dtype, backend: str, batch: int) -> None:
    torch.manual_seed(0)
    model = FishGPT(fish_s(delta_backend=backend)).cuda().train()
    ids = torch.randint(0, model.config.vocab_size, (batch, 1024), device="cuda")
    try:
        for step in range(13):
            if step == 3:  # the first steps include compiling kernels
                torch.cuda.synchronize()
                start = time.perf_counter()
            with torch.autocast("cuda", dtype=dtype):
                loss, _ = model.loss(ids, mtp_weight=0.3)
            loss.backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        per_step = (time.perf_counter() - start) / 10
        memory = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"  {backend:<8} batch {batch}: {batch * 1024 / per_step:>9,.0f} tokens/s"
            f"   ({per_step * 1000:.0f} ms/step, peak GPU memory {memory:.1f} GB)"
        )
    finally:
        del model


def run_check_9() -> None:
    """Check 9: Phase A upgrades on CUDA (Liger CE, varlen FlashAttention, fla cu_seqlens, dynamic compile)."""
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(f"\nGPU: {name} (compute capability {major}.{minor}), check 9 in {str(dtype).replace('torch.', '')}")

    ok = True
    ok &= check_liger_ce(dtype)
    ok &= check_varlen_attn(dtype)
    ok &= check_fla_cu_seqlens(dtype)
    ok &= check_phase_a_models("cuda")
    print(f"\nCheck 9 result: {'PASS' if ok else 'FAIL'}")


def check_varlen_attn(dtype: torch.dtype) -> bool:
    """Verify native varlen FlashAttention (fish_l head_dim=256, GQA 8/2) and bf16 causal conv."""
    major = torch.cuda.get_device_capability(0)[0]
    if not varlen_attn_available() or major < 8:
        print("\nPyTorch varlen FlashAttention: SKIP (requires PyTorch varlen_attn + sm_80+)")
        return True
    print("\nPyTorch varlen FlashAttention (fish_l head_dim=256, GQA 8/2) vs dense-masked SDPA:")
    torch.manual_seed(0)
    batch, time_, h_q, h_kv, dim = 2, 512, 8, 2, 256
    ids = torch.ones((batch, time_), dtype=torch.long, device="cuda")
    ids[0, 112] = 0
    ids[0, 299] = 0
    ids[1, 88] = 0
    ids[1, 375] = 0
    doc_ids = doc_ids_from_eos(ids, eos_id=0)
    cu = cu_seqlens_from_doc_ids(doc_ids.cpu()).cuda()
    scale = dim ** -0.5

    q_base = torch.randn(batch, h_q, time_, dim, device="cuda", dtype=dtype) * 0.5
    k_base = torch.randn(batch, h_kv, time_, dim, device="cuda", dtype=dtype) * 0.5
    v_base = torch.randn(batch, h_kv, time_, dim, device="cuda", dtype=dtype) * 0.5
    grad_out = torch.randn(batch, h_q, time_, dim, device="cuda", dtype=dtype)

    ok = True
    rms_limit = 3e-2 if dtype == torch.bfloat16 else 1e-2
    try:
        # Reference: fp32 dense-masked SDPA
        q_r, k_r, v_r = (x.float().clone().requires_grad_() for x in (q_base, k_base, v_base))
        causal = torch.ones((time_, time_), dtype=torch.bool, device="cuda").tril()
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
        mask = same_doc[:, None] & causal[None, None]
        out_r = F.scaled_dot_product_attention(q_r, k_r, v_r, attn_mask=mask, scale=scale, enable_gqa=True)
        out_r.backward(grad_out.float())
        ref = [out_r.detach().float(), q_r.grad.float(), k_r.grad.float(), v_r.grad.float()]

        # Test: varlen FlashAttention in training dtype
        q_t, k_t, v_t = (x.clone().requires_grad_() for x in (q_base, k_base, v_base))
        out_t = _varlen_attend(q_t, k_t, v_t, cu, scale=scale)
        out_t.backward(grad_out)
        got = [out_t.detach().float(), q_t.grad.float(), k_t.grad.float(), v_t.grad.float()]

        for name, r, g in zip(["output", "grad q", "grad k", "grad v"], ref, got):
            rms, worst = errors(r, g)
            good = math.isfinite(rms) and rms < rms_limit
            ok &= good
            print(f"  {name:<26} low {rms:>8.1e} / {worst:.1e}" + ("" if good else "   <-- too far"))

        # Zero cross-doc leak check: perturb segment 0 [0:113], segment 1 [113:300] must be bit-identical.
        with torch.no_grad():
            q_b, k_b, v_b = q_base.clone(), k_base.clone(), v_base.clone()
            for x in (q_b, k_b, v_b):
                x[0, :, :113] = x[0, :, :113] * -1.7 + 0.5
            out_a = _varlen_attend(q_base, k_base, v_base, cu, scale=scale)
            out_b = _varlen_attend(q_b, k_b, v_b, cu, scale=scale)
            leak = (out_a[0, :, 113:300] - out_b[0, :, 113:300]).abs().max().item()
        good = leak == 0.0
        ok &= good
        print(f"  {'cross-doc leak (max abs)':<26} {leak:>13.1e}" + ("" if good else "   <-- leaked!"))

        # Verify token-major _causal_depthwise_conv_btc matches causal_depthwise_conv (fwd + bwd + dtype + zero leak).
        x_btc_base = torch.randn(batch, time_, 64, device="cuda", dtype=dtype) * 0.5
        w_conv_base = torch.randn(64, 1, 4, device="cuda", dtype=torch.float32) * 0.5
        g_conv = torch.randn_like(x_btc_base)
        x_ref = x_btc_base.float().clone().requires_grad_()
        w_ref = w_conv_base.clone().requires_grad_()
        y_ref = causal_depthwise_conv(F.pad(x_ref.transpose(1, 2), (3, 0)), w_ref, doc_ids=doc_ids).transpose(1, 2)
        y_ref.backward(g_conv.float())
        x_btc = x_btc_base.clone().requires_grad_()
        w_btc = w_conv_base.clone().requires_grad_()
        y_btc = _causal_depthwise_conv_btc(x_btc, w_btc, doc_ids=doc_ids)
        y_btc.backward(g_conv)
        conv_ok = y_btc.dtype == dtype
        for name, r, g in zip(
            ["conv_btc output", "conv_btc grad x", "conv_btc grad w"],
            [y_ref.detach(), x_ref.grad, w_ref.grad],
            [y_btc.detach().float(), x_btc.grad.float(), w_btc.grad.float()],
        ):
            rms, worst = errors(r, g)
            good = math.isfinite(rms) and rms < rms_limit
            conv_ok &= good
            print(f"  {name:<26} low {rms:>8.1e} / {worst:.1e}" + ("" if good else "   <-- too far"))
        with torch.no_grad():
            x_pert = x_btc_base.clone()
            x_pert[0, :113] = x_pert[0, :113] * -1.7 + 0.5
            c_leak = (
                _causal_depthwise_conv_btc(x_btc_base, w_conv_base, doc_ids=doc_ids)[0, 113:300]
                - _causal_depthwise_conv_btc(x_pert, w_conv_base, doc_ids=doc_ids)[0, 113:300]
            ).abs().max().item()
        conv_ok &= c_leak == 0.0
        ok &= conv_ok
        print(f"  {'conv_btc dtype / leak':<26} {str(y_btc.dtype).replace('torch.', ''):>8} / {c_leak:.1e}"
              + ("" if conv_ok else "   <-- mismatch!"))

        # Verify full zero-transpose GatedAttention (fused qkv + varlen) matches fp32 dense-masked SDPA.
        attn_cfg = fish_l(rope_theta=100_000.0)
        attn = GatedAttention(attn_cfg).cuda()
        rotary = RotaryEmbedding(attn_cfg).cuda()
        pos = positions_from_doc_ids(doc_ids)
        x_a_base = torch.randn(batch, time_, attn_cfg.hidden_size, device="cuda", dtype=dtype) * 0.3
        g_a = torch.randn_like(x_a_base)
        # Reference: fp32 dense-masked path (cu_seqlens=None)
        x_ar = x_a_base.float().clone().requires_grad_()
        cos_r, sin_r = rotary(pos, torch.float32)
        y_ar = attn(x_ar, cos_r, sin_r, doc_ids=doc_ids, cu_seqlens=None)
        y_ar.backward(g_a.float())
        grad_xr = x_ar.grad.detach().float()
        attn.zero_grad(set_to_none=True)
        # Test: bf16 autocast fused qkv + zero-transpose varlen path
        x_at = x_a_base.clone().requires_grad_()
        cos_t, sin_t = rotary(pos, dtype)
        with torch.autocast("cuda", dtype=dtype):
            y_at = attn(x_at, cos_t, sin_t, doc_ids=doc_ids, cu_seqlens=cu)
        y_at.backward(g_a)
        for name, r, g in zip(
            ["GatedAttn varlen out", "GatedAttn varlen grad x"],
            [y_ar.detach().float(), grad_xr],
            [y_at.detach().float(), x_at.grad.detach().float()],
        ):
            rms, worst = errors(r, g)
            good = math.isfinite(rms) and rms < rms_limit
            ok &= good
            print(f"  {name:<26} low {rms:>8.1e} / {worst:.1e}" + ("" if good else "   <-- too far"))
    except Exception as e:
        ok = False
        print(f"  varlen_attn failed: {type(e).__name__}: {str(e)[:250]}")
    return ok


def check_liger_ce(dtype: torch.dtype) -> bool:
    """Compare Liger fused linear CE vs checkpointed chunked_cross_entropy in `dtype` on CUDA."""
    if not liger_available():
        print("\nLiger fused linear CE: SKIP (liger-kernel not installed; run !pip install -q liger-kernel)")
        return True
    print("\nLiger fused linear cross-entropy vs chunked_cross_entropy:")
    torch.manual_seed(0)
    limit = 2e-2
    ok = True
    n_tok, dim, vocab = 2048, 1024, 49152
    h_base = torch.randn(n_tok, dim, device="cuda", dtype=dtype) * 0.5
    w_base = torch.randn(vocab, dim, device="cuda", dtype=torch.float32) * 0.02
    targets_full = torch.randint(0, vocab, (n_tok,), device="cuda")
    targets_masked = targets_full.clone()
    targets_masked[torch.rand(n_tok, device="cuda") < 0.4] = IGNORE

    def run_pair(targets, compiled: bool = False):
        out = {}
        for use_liger in (False, True):
            h = h_base.clone().requires_grad_()
            w = w_base.clone().requires_grad_()
            fn = lambda hh, ww: chunked_cross_entropy(hh, ww, targets, chunk_tokens=1024, use_liger=use_liger)
            if compiled:
                fn = torch.compile(fn)
            with torch.autocast("cuda", dtype=dtype):
                loss = fn(h, w)
            loss.backward()
            out[use_liger] = (loss.detach().float(), h.grad.detach().float(), w.grad.detach().float())
        return out[False], out[True]

    for tag, targets, compiled in [
        ("unmasked", targets_full, False),
        ("masked (40% IGNORE)", targets_masked, False),
        ("compiled + masked", targets_masked, True),
    ]:
        print(f"  ... {tag}", flush=True)
        try:
            ref, got = run_pair(targets, compiled=compiled)
            for name, r, g in zip(["loss", "grad h", "grad weight"], ref, got):
                rms, _ = errors(r, g)
                good = math.isfinite(rms) and rms < limit
                ok &= good
                print(f"  {f'{tag}: {name}':<36} {rms:>10.1e}" + ("" if good else "   <-- too far"))
        except Exception as e:
            ok = False
            print(f"  {tag:<36} {'failed':>10}   <-- {type(e).__name__}: {str(e)[:200]}")
    return ok


def check_fla_cu_seqlens(dtype: torch.dtype) -> bool:
    """Verify fla_gated_delta_rule with cu_seqlens matches chunk_gated_delta_rule and has zero cross-doc leak."""
    if not fla_available():
        print("\nfla cu_seqlens boundary isolation: SKIP (fla-core not installed)")
        return True
    print("\nfla cu_seqlens boundary isolation vs chunk_gated_delta_rule:")
    torch.manual_seed(0)
    batch, time_, kh, vh, dim = 2, 512, 4, 8, 128
    # Uneven segments across both rows (non-multiples of 64, matching real packed documents).
    cu = torch.tensor([0, 113, 300, 512, 601, 888, 1024], dtype=torch.long, device="cuda")
    q = torch.randn(batch, time_, kh, dim, device="cuda")
    k = torch.randn(batch, time_, kh, dim, device="cuda")
    v = torch.randn(batch, time_, vh, dim, device="cuda")
    g = -torch.rand(batch, time_, vh, device="cuda") * 3
    beta = torch.rand(batch, time_, vh, device="cuda")
    inputs = [x if i == 3 else x.to(dtype).float() for i, x in enumerate((q, k, v, g, beta))]
    grad_out = torch.randn_like(v).to(dtype).float()

    def run_packed(fn, run_dtype):
        leaves = [x.to(torch.float32 if i == 3 else run_dtype).clone().requires_grad_() for i, x in enumerate(inputs)]
        out, _ = fn(*leaves, cu_seqlens=cu)
        out.backward(grad_out.to(out.dtype))
        return [out.detach().float()] + [x.grad.detach().float() for x in leaves]

    ok = True
    rms_limit = 3e-2 if dtype == torch.bfloat16 else 1e-2
    try:
        print("  ... comparing chunked fp32 vs fla fp32 and fla low-precision", flush=True)
        ref = run_packed(chunk_gated_delta_rule, torch.float32)
        fla32 = run_packed(fla_gated_delta_rule, torch.float32)
        fla_low = run_packed(fla_gated_delta_rule, dtype)
        for name, r, a, b in zip(["output", "grad q", "grad k", "grad v", "grad g", "grad beta"], ref, fla32, fla_low):
            rms32, _ = errors(r, a)
            rms_low, worst_low = errors(r, b)
            good = rms32 < 5e-3 and rms_low < rms_limit
            ok &= good
            print(f"  {name:<26} fp32 {rms32:>8.1e}   low {rms_low:>8.1e} / {worst_low:.1e}"
                  + ("" if good else "   <-- too far"))

        # Exact zero-leak check: perturb segment 0 [0:113], segment 1 [113:300] must not budge at all.
        print("  ... checking zero cross-document leak", flush=True)
        with torch.no_grad():
            leaves_a = [x.to(torch.float32 if i == 3 else dtype).clone() for i, x in enumerate(inputs)]
            leaves_b = [x.clone() for x in leaves_a]
            for x in leaves_b:
                x[0, :113] = x[0, :113] * -1.7 + 0.5
            out_a, _ = fla_gated_delta_rule(*leaves_a, cu_seqlens=cu)
            out_b, _ = fla_gated_delta_rule(*leaves_b, cu_seqlens=cu)
            leak = (out_a[0, 113:300] - out_b[0, 113:300]).abs().max().item()
        good = leak == 0.0
        ok &= good
        print(f"  {'cross-doc leak (max abs)':<26} {leak:>13.1e}" + ("" if good else "   <-- leaked!"))
    except Exception as e:
        ok = False
        print(f"  fla cu_seqlens failed: {type(e).__name__}: {str(e)[:250]}")
    return ok


def check_phase_a_models(device: str) -> bool:
    """Compiled loss + backward + step across varying cu_seqlens doc counts, dense MTP, and router z-loss."""
    from torch import _dynamo

    _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 128)
    if hasattr(_dynamo.config, "accumulated_cache_size_limit"):
        _dynamo.config.accumulated_cache_size_limit = max(
            _dynamo.config.accumulated_cache_size_limit, 1024
        )
    dev = torch.device(device)
    print("\nPhase A compiled model step (varying packed cu_seqlens + dense MTP + router z-loss):")
    ok = True
    configs = [
        ("dense + doc_ids + MTP", FishConfig(
            vocab_size=1024, hidden_size=128, num_layers=4, full_attention_interval=4, intermediate_size=384,
            num_attention_heads=2, num_key_value_heads=1, head_dim=64, linear_num_key_heads=2,
            linear_num_value_heads=2, linear_key_head_dim=64, linear_value_head_dim=64,
            delta_backend="auto" if dev.type == "cuda" else "chunked", mtp_num_layers=1, rope_theta=100_000.0,
        )),
        ("moe + dense MTP + z-loss", FishConfig(
            vocab_size=1024, hidden_size=128, num_layers=4, full_attention_interval=4, intermediate_size=384,
            num_attention_heads=2, num_key_value_heads=1, head_dim=64, linear_num_key_heads=2,
            linear_num_value_heads=2, linear_key_head_dim=64, linear_value_head_dim=64,
            delta_backend="auto" if dev.type == "cuda" else "chunked", mtp_num_layers=1, rope_theta=100_000.0,
            num_experts=16, num_experts_per_tok=4, moe_intermediate_size=64,
            shared_expert_intermediate_size=64, router_z_loss_coef=1e-4,
        )),
    ]
    split_patterns = [([45], [80]), ([20, 60, 100], [35, 90]), ([10, 30, 50, 70, 90, 110], [15, 45, 75, 105])]
    for label, cfg in configs:
        print(f"  ... {label}", flush=True)
        try:
            torch.manual_seed(0)
            model = FishGPT(cfg).to(dev).train()
            if cfg.num_experts > 0:
                assert not model.mtp.layers[0].is_moe, "MTP layer should be dense SwiGLU"
            optimizers = build_optimizers(model, lr=2e-3, weight_decay=0.1)
            loss_fn = torch.compile(model.loss, backend="inductor" if dev.type == "cuda" else "eager")
            finite = True
            for s0, s1 in split_patterns:
                ids = torch.randint(1, cfg.vocab_size, (2, 128), device=dev)
                ids[0, s0] = 0
                ids[1, s1] = 0
                doc_ids = doc_ids_from_eos(ids, eos_id=0)
                cu = cu_seqlens_from_doc_ids(doc_ids.cpu()).to(dev)
                mtp_cu = cu_seqlens_from_doc_ids(doc_ids[:, :-1].cpu()).to(dev)
                _dynamo.mark_dynamic(cu, 0)
                _dynamo.mark_dynamic(mtp_cu, 0)
                with autocast(dev):
                    loss, parts = loss_fn(ids, mtp_weight=0.3, doc_ids=doc_ids, cu_seqlens=cu, mtp_cu_seqlens=mtp_cu)
                loss.backward()
                for opt in optimizers:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                finite &= math.isfinite(loss.item()) and "mtp" in parts and (cfg.num_experts == 0 or "z_loss" in parts)
            ok &= finite
            z_str = f", z_loss {parts['z_loss'].item():.2f}" if "z_loss" in parts else ""
            print(f"  {label:<28} loss {loss.item():.2f}, mtp {parts['mtp'].item():.2f}{z_str}"
                  + ("" if finite else "   <-- unexpected"))
        except Exception as e:
            ok = False
            print(f"  {label:<28} failed   <-- {type(e).__name__}: {str(e)[:200]}")
    return ok


def run_g4_speed() -> None:
    """Measure compiled bf16 training throughput and peak VRAM for fish_l and fish_m_moe at seq_len=2048."""
    from torch import _dynamo

    _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 128)
    if hasattr(_dynamo.config, "accumulated_cache_size_limit"):
        _dynamo.config.accumulated_cache_size_limit = max(
            _dynamo.config.accumulated_cache_size_limit, 1024
        )
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    use_varlen = varlen_attn_available() and major >= 8
    print(f"\nG4 throughput probe on {name} (compute capability {major}.{minor}), seq_len=2048, "
          f"MTP=0.3, isolate_docs=True, liger={liger_available()}, fla={fla_available()}, varlen={use_varlen}:")
    probes = [
        ("fish_l", fish_l(rope_theta=100_000.0), (16, 32)),
        ("fish_m_moe", fish_m_moe(rope_theta=100_000.0, router_z_loss_coef=1e-4), (8, 16)),
    ]
    split_patterns = ([1024], [400, 900, 1500], [250, 600, 1000, 1400, 1800])
    for label, cfg, batches in probes:
        for mb in batches:
            print(f"  ... timing {label} at micro_batch={mb}", flush=True)
            model = None
            try:
                torch.manual_seed(0)
                model = FishGPT(cfg).cuda().train()
                loss_fn = torch.compile(model.loss)
                # Cycle through different doc-split counts to mirror real packed batches (dynamic cu_seqlens).
                prepared = []
                for splits in split_patterns:
                    ids = torch.randint(1, cfg.vocab_size, (mb, 2048), device="cuda")
                    ids[:, splits] = 0
                    doc_ids = doc_ids_from_eos(ids, eos_id=0)
                    cu = cu_seqlens_from_doc_ids(doc_ids.cpu()).cuda()
                    mtp_cu = cu_seqlens_from_doc_ids(doc_ids[:, :-1].cpu()).cuda()
                    _dynamo.mark_dynamic(cu, 0)
                    _dynamo.mark_dynamic(mtp_cu, 0)
                    prepared.append((ids, doc_ids, cu, mtp_cu))
                torch.cuda.reset_peak_memory_stats()
                for step in range(13):
                    if step == 3:
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                    ids, doc_ids, cu, mtp_cu = prepared[step % len(prepared)]
                    with torch.autocast("cuda", dtype=dtype):
                        loss, _ = loss_fn(ids, mtp_weight=0.3, doc_ids=doc_ids, cu_seqlens=cu, mtp_cu_seqlens=mtp_cu)
                    loss.backward()
                    model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                per_step = (time.perf_counter() - start) / 10
                mem_gb = torch.cuda.max_memory_allocated() / 1e9
                print(f"  {label:<12} mb={mb:<2}: {mb * 2048 / per_step:>9,.0f} tokens/s"
                      f"   ({per_step * 1000:.0f} ms/step, peak VRAM {mem_gb:.1f} GB)")
            except torch.OutOfMemoryError:
                print(f"  {label:<12} mb={mb:<2}: out of GPU memory")
            finally:
                del model
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main(sys.argv[1:])
