"""Checks 7 and 8, for a Colab GPU. Check 7 passed on a T4 (fp16) and an L4 (bf16); on an
A100 only the speed test is still needed, and only when the owner approves the session.

    !pip install -q fla-core==0.6.0
    !python -u gpu_check.py            # check 7, everything
    !python -u gpu_check.py 2 3        # only kernel comparisons 2 and 3
    !python -u gpu_check.py speed      # only the speed test
    !python -u gpu_check.py 8          # only check 8, the mixture-of-experts kernels (A100, L4, H100)

1. The flash-linear-attention kernel gives the same outputs and gradients as our chunked
   PyTorch version, in the precision this GPU trains in (bf16, or fp16 on a T4).
2. A fish_s forward and backward pass runs, and how many tokens per second it manages with
   each kernel.

Check 8 (needs no fla-core): for a fish_s_moe-sized block of routed experts, the grouped path
(torch's grouped_mm, bf16) gives the same output and gradients as the loop in float32; it also
compiles as one graph, and an expert that gets no tokens gets exactly zero gradient.

It says what it's doing before each step, so if the runtime dies the last line shows where.
"""

import sys
import time

import torch

from fishgpt.config import fish_s
from fishgpt.kernels.gated_delta import chunk_gated_delta_rule, fla_available, fla_gated_delta_rule
from fishgpt.model import FishGPT
from fishgpt.moe import experts_grouped, experts_loop, route

# (batch, time, key heads, value heads). The 2nd has more value heads than key heads.
COMPARISONS = [(2, 512, 4, 4), (2, 300, 4, 8), (1, 2048, 8, 8)]


def main(args: list[str]) -> None:
    if not torch.cuda.is_available():
        print("No CUDA GPU here. Switch the runtime to a T4 (or L4) GPU first.")
        return
    if "8" in args:
        run_check_8()
        args = [a for a in args if a != "8"]
        if not args:
            return
    which = [int(a) for a in args if a.isdigit()] or ([] if args else [1, 2, 3])
    run_speed = not args or "speed" in args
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
    `mm=None` means F.grouped_mm; the CPU test passes a stand-in.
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
    # Round to the low precision once, so both paths start from identical numbers.
    x32, gate_up32, down32 = (t.to(dtype).float() for t in (x32, gate_up32, down32))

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
    print(f"  (pass: typical error under {limit:.0e}; compiled output matches; the empty expert's gradient is exactly 0)")
    return bool(ok)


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


if __name__ == "__main__":
    main(sys.argv[1:])
