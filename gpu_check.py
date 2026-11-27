"""Check 7, for a Colab GPU (a T4 first, an L4 if needed; not an A100).

    !pip install -q fla-core==0.6.0
    !python gpu_check.py

1. The flash-linear-attention kernel gives the same outputs and gradients as our chunked
   PyTorch version, in the precision this GPU trains in (bf16, or fp16 on a T4).
2. A fish_s forward and backward pass runs, and how many tokens per second it manages with
   each kernel.
"""

import time

import torch

from fishgpt.config import fish_s
from fishgpt.kernels.gated_delta import chunk_gated_delta_rule, fla_available, fla_gated_delta_rule
from fishgpt.model import FishGPT


def main() -> None:
    if not torch.cuda.is_available():
        print("No CUDA GPU here. Switch the runtime to a T4 (or L4) GPU first.")
        return
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    print(f"GPU: {name} (compute capability {major}.{minor}), testing in {str(dtype).replace('torch.', '')}")

    verdict = "PASS"
    if not fla_available():
        print("\nflash-linear-attention is not installed: run  !pip install -q fla-core==0.6.0")
        verdict = "FALLBACK"
    else:
        try:
            ok = compare_kernels(dtype)
            verdict = "PASS" if ok else "FAIL"
        except Exception as e:  # installs but won't compile or run on this GPU
            print(f"\nflash-linear-attention installed but failed to run here: {type(e).__name__}: {str(e)[:300]}")
            verdict = "FALLBACK"
        if verdict == "PASS" and dtype == torch.float16:
            verdict = "PARTIAL (fp16 only; training on an A100 uses bf16, so repeat on an L4)"

    speed(dtype, use_fla=verdict.startswith(("PASS", "PARTIAL")))
    print(f"\nCheck 7 result: {verdict}")


def compare_kernels(dtype) -> bool:
    print("\nKernel agreement, flash-linear-attention vs our chunked PyTorch version:")
    torch.manual_seed(0)
    ok = True
    for batch, time_, key_heads, value_heads in [(2, 512, 4, 4), (2, 300, 4, 8), (1, 2048, 8, 8)]:
        q = torch.randn(batch, time_, key_heads, 128, device="cuda")
        k = torch.randn(batch, time_, key_heads, 128, device="cuda")
        v = torch.randn(batch, time_, value_heads, 128, device="cuda")
        g = -torch.rand(batch, time_, value_heads, device="cuda") * 3
        beta = torch.rand(batch, time_, value_heads, device="cuda")
        state0 = torch.randn(batch, value_heads, 128, 128, device="cuda") * 0.1
        results = {}
        for label, fn, cast in [("ours", chunk_gated_delta_rule, torch.float32), ("fla", fla_gated_delta_rule, dtype)]:
            # As inside the model: q, k, v and beta in the training precision, g always fp32.
            inputs = [x.to(torch.float32 if i == 3 else cast).clone().requires_grad_() for i, x in enumerate((q, k, v, g, beta))]
            out, state = fn(*inputs, initial_state=state0, output_final_state=True)
            (out.float().square().mean() + state.float().square().mean()).backward()
            results[label] = [out.float(), state.float()] + [x.grad.float() for x in inputs]
        names = ["output", "final memory", "grad q", "grad k", "grad v", "grad g", "grad beta"]
        worst = 0.0
        for n, a, b in zip(names, results["ours"], results["fla"]):
            rel = ((a - b).abs().max() / a.abs().max().clamp_min(1e-6)).item()
            worst = max(worst, rel)
            print(f"  [{batch}x{time_}, heads {key_heads}/{value_heads}] {n:<13} relative max diff {rel:.1e}")
        tolerance = 5e-2 if dtype == torch.bfloat16 else 1e-2
        ok &= worst < tolerance
    return ok


def speed(dtype, use_fla: bool) -> None:
    print("\nfish_s forward + backward, batch 8 x 1024 tokens:")
    for backend in (["fla"] if use_fla else []) + ["chunked"]:
        torch.manual_seed(0)
        model = FishGPT(fish_s(delta_backend=backend)).cuda().train()
        ids = torch.randint(0, model.config.vocab_size, (8, 1024), device="cuda")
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
        print(f"  {backend:<8} {8 * 1024 / per_step:>9,.0f} tokens/s   ({per_step * 1000:.0f} ms/step, peak memory {memory:.1f} GB)")
        del model
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
