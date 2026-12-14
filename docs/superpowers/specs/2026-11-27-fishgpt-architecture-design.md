# fishgpt model architecture: design

Date: 2026-11-27. Status: approved by the owner on 2026-11-27.

## Why

The goal is to build a small, current language model from scratch and understand every
part of it, and to start learning GPU programming along the way. (This reading of the goal
is ours; the owner hasn't corrected it.) The owner wrote an earlier model this year (MLA
attention, top-2 of 8 MoE, YaRN RoPE; now in `model.py` / `Config.py`) and wants to move it
up to what labs use today. After looking at current Qwen and Nemotron models, the owner
chose to copy the **Qwen3.5-0.8B** language model design.

**How it gets built (the owner's choice):** Claude builds each part test-first. As each
part passes its checks, Claude explains in plain terms how it works. The owner can take
over any part at any time. The owner's own hands-on GPU work is the follow-up project:
writing our own gated-delta kernel, with this build's tests as its reference.

## Goals

1. A `fishgpt` model package that reproduces the Qwen3.5-0.8B language model **exactly**,
   proven by loading Qwen's published weights and matching Hugging Face's reference
   implementation, number for number.
2. The same code builds shrunk versions of that design for training on Colab: preset
   **S** (width 512, 12 layers) first, then preset **M** (width 768, 16 layers).
3. Gated DeltaNet with a fast GPU path (the flash-linear-attention Triton kernel) and a
   pure PyTorch path that runs on the Mac, each checked against the other.
4. Text generation with proper caches: a KV cache for the attention layers, plus a
   recurrent state and a convolution state for the DeltaNet layers.

## Non-goals for this design

- Data, tokenizer choice for training, the training loop, optimizer setup (Muon + AdamW),
  learning-rate schedule and checkpointing. These are the **next** design, written after
  this one is built.
- Our own Triton or CUDA DeltaNet kernel. That's the follow-up GPU-programming project,
  and it will use this design's PyTorch and flash-linear-attention paths as references.
- Hyper-connections, mHC or Qwen's "gated residual". These come later as an experiment
  that is switched off by default, because they would break the weight check.
- Qwen's vision encoder, MoE, sparse attention, sliding windows and YaRN.
  (A mixture-of-experts variant was added later: see `docs/superpowers/specs/2026-12-13-moe-pilot-design.md`.)
- Tensor-parallel layers (`ColumnParallelLinear` / `RowParallelLinear`). Training uses one
  GPU, so there's nothing to split, and the layers would add code without changing a
  single result. Every projection is a plain `nn.Linear`. Building them could be a small
  standalone exercise later, kept out of the model.
- Training on more than one GPU in any form.

## Anti-goals (things that would make this a failure even if it ran)

- Spending A100 time on debugging. Debug on the Mac, on Colab's free CPU runtime, or on a
  T4. An A100 is used only when the owner says so.
- Any part that "looks right" without a numeric check proving it.
- Changing the design away from Qwen3.5 in a way that breaks the weight check.

## Constraints

- **Mac:** Apple M4 Pro with 24 GB of memory and 32 GB of free disk. PyTorch 2.15 runs on
  the `mps` device. There's no Triton and no CUDA here. Python 3.12 lives in `.venv`,
  set up with uv. `torch.optim.Muon` and `torch._grouped_mm` exist in this build.
- **Colab:** one GPU per session. An A100 costs about 13 compute units an hour; a T4 costs
  far less. Sessions disconnect. Code reaches Colab through `git pull` from the private
  GitHub repo, using `colab.ipynb`.
- **Reference implementation:** transformers 5.24.1, `transformers/models/qwen3_5/modeling_qwen3_5.py`.
  It falls back to pure PyTorch when flash-linear-attention isn't installed, which is
  what makes it usable as a reference on the Mac. It ignores the MTP weights
  (`_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]`).
- **Reference weights:** `Qwen/Qwen3.5-0.8B` on Hugging Face. Apache-2.0 license, not
  gated, about 1.75 GB in bf16. It's a single safetensors file with these prefixes:
  `model.language_model.*` (752.4M parameters, the part we copy), `mtp.*` (20.5M) and
  `model.visual.*` (100.6M, not used).

## Approaches considered

1. **Which design to copy.** The options were: keep the old MLA + MoE model; a
   Nemotron-style Mamba-2 hybrid; Qwen's Qwen4 preview (Qwen3.8-Flash-Next, with sparse
   attention, gated residual streams and n-gram embeddings); or Qwen3.5-0.8B.
   **The owner picked Qwen3.5-0.8B.** It's well documented, small enough to check on
   the Mac, and has a pure PyTorch reference. The Qwen4 preview's extra parts only pay
   off at very long context or huge scale.
2. **What size to train.** Training the exact 0.8B size would take about 150 A100 hours
   (about 2,000 compute units) at 20 tokens per parameter. Preset S takes about 2 hours
   and preset M about 10. **Agreed:** the code builds the exact shape for the weight check
   only, and training starts with S, moving to M if S goes well.
3. **How to run Gated DeltaNet fast.** The options were: (a) write our own Triton kernel
   now; (b) use flash-linear-attention's kernel on the GPU and our own PyTorch version
   everywhere else; (c) PyTorch only, sped up with `torch.compile`. **Our call: (b).** It's
   the fastest way to a proven model, (a) becomes the follow-up project with (b) as its
   reference, and (c) is the fallback if flash-linear-attention won't install on Colab.
4. **Tensor-parallel layers.** An earlier draft built them into every projection, with
   size 1 as the default. **The owner dropped them:** with one GPU they do nothing, and
   they cost roughly a sixth of the build. That cost included per-process weight slicing,
   a gradient fix for norm weights shared across heads, a two-process test, and limits on
   head counts.
5. **Who writes the code.** The options were: Claude builds and explains; the owner writes
   the core parts against tests Claude prepares; or a mix. **The owner picked: Claude
   builds and explains.**
6. **Which GPU checks the fast kernel.** The options were: a T4, then an L4 if
   flash-linear-attention won't run on a T4; or a T4 only, with the kernel check waiting
   for the first approved A100 session. **The owner picked: T4, then L4.**

## The design

### Architecture: exact Qwen3.5-0.8B language model

Everything below is taken from the transformers code and the checkpoint's weight list,
except MTP: transformers has no MTP forward pass at all (see that item). Shapes are
`[out, in]` as stored, for the 0.8B preset.

- **Embedding:** `embed_tokens [248320, 1024]`, with no scaling. The output layer reuses
  the same matrix (tied).
- **24 decoder layers.** Layer `i` is full attention when `i % 4 == 3`, and Gated
  DeltaNet otherwise. Each layer computes:
  `h = h + mixer(norm1(h))`, then `h = h + mlp(norm2(h))`.
- **RMSNorm, "zero-centred":** `x * rsqrt(mean(x²) + 1e-6) * (1 + w)`, computed in fp32
  and then cast back. `w` starts at **zero**. This is used for the layer norms, the final
  norm, the attention `q_norm`/`k_norm`, and the MTP norms.
- **MLP:** SwiGLU, `down(silu(gate(x)) * up(x))`, with feed-forward width 3584 and no
  biases.
- **Gated DeltaNet layer** (weights under `linear_attn.*`):
  - `in_proj_qkv [6144, 1024]` produces q, k and v. They are concatenated **in that order**,
    each 2048 wide (16 heads × 128).
  - `conv1d [6144, 1, 4]`: depthwise and causal (left padding of 3), no bias, with SiLU
    after it. It runs over the concatenated q, k and v.
  - `in_proj_z [2048, 1024]` produces the output gate. `in_proj_b [16, 1024]` gives
    `beta = sigmoid(b)`. `in_proj_a [16, 1024]` gives
    `g = -exp(A_log) * softplus(a + dt_bias)`, computed in fp32. `A_log [16]` is stored in
    fp32 and `dt_bias [16]` in bf16.
  - q and k are L2-normalized per head (`x * rsqrt(sum(x²) + 1e-6)`, in fp32), and q is
    scaled by `128^-0.5`.
  - The gated delta rule per head, with state `S` of shape `[128, 128]` starting at zero:
    `S = exp(g_t) * S`, then `S = S + k_t ⊗ beta_t (v_t − Sᵀk_t)`, then `o_t = Sᵀ q_t`.
    All of this math runs in fp32.
  - Output: a gated RMSNorm per head, `norm(o) * w * silu(z)`. Here `w [128]` is stored in
    fp32 and starts at **one** (not zero-centred). Then `out_proj [1024, 2048]`.
  - When value heads outnumber key heads, each q/k head serves
    `num_v_heads / num_k_heads` consecutive value heads (`repeat_interleave`). This is
    16/16 at 0.8B, but the code must support it.
- **Gated attention layer** (weights under `self_attn.*`):
  - `q_proj [4096, 1024]` is viewed as `[..., 8 heads, 512]` and split into
    **query (first 256) and gate (last 256) within each head**.
    `k_proj [512, 1024]` and `v_proj [512, 1024]` give 2 KV heads of size 256.
  - `q_norm`/`k_norm` (zero-centred RMSNorm over the 256 dimensions) are applied
    **before** RoPE.
  - **RoPE:** only the first 64 of each head's 256 dimensions are rotated, in
    rotate-half style (non-interleaved). It uses `theta = 10,000,000` and
    `inv_freq = theta^(-arange(0, 64, 2) / 64)`. Qwen's multimodal RoPE ("mrope") reduces
    to this for text-only input, because all three position streams are equal.
  - Causal attention with softmax scale `256^-0.5` and grouped-query attention (8 query
    heads, 2 KV heads). Then `attn * sigmoid(gate)`, then `o_proj [1024, 2048]`. No biases.
- **Final** zero-centred RMSNorm, then the tied output layer.
- **MTP (predicts the token after next):** weights `mtp.pre_fc_norm_embedding`,
  `mtp.pre_fc_norm_hidden`, `mtp.fc [1024, 2048]`, one full-attention decoder layer
  `mtp.layers.0.*`, then `mtp.norm`. It shares the main model's embedding and output
  layer. At position t it combines the main model's final hidden state at t with the
  embedding of token t+1, and predicts token t+2. The combining step is
  `fc(cat(norm_e(embed), norm_h(hidden)))`. **No reference code exists for this, so two
  things are unconfirmed:** the concatenation order, and whether "the main model's final
  hidden state" is taken before or after `model.language_model.norm`. The builder settles
  both from the real weights (check 5). This version supports one MTP step. Qwen's model
  card says MTP was "trained with multi-steps"; using more steps is for the training
  design.
- **Initialization for training from scratch:** follow transformers `_init_weights`,
  including its base rule. Linear, embedding **and conv1d** weights are normal with std
  0.02; transformers overrides PyTorch's default for conv1d. Zero-centred norms start at 0
  and the gated norm at 1. `dt_bias` starts at 1 and `A_log = log(U(0.01, 16))`.

### Size presets

These are config presets in one file. Shrunk presets keep Qwen's proportions and change
only the width, depth and vocabulary:
- head size 128 for DeltaNet and 256 for attention
- DeltaNet key width and value width = 2 × model width
- attention query width = 2 × model width, with query:KV heads at 4:1
- feed-forward width = 3.5 × model width
- one attention layer in every 4
- MTP included

| Preset | Width | Layers | Vocabulary | Use |
|---|---|---|---|---|
| `qwen35_08b` | 1024 | 24 | 248,320 (Qwen) | the weight check only |
| `fish_s` | 512 | 12 | 50,304 (GPT-2 via tiktoken, padded) | first training runs |
| `fish_m` | 768 | 16 | 50,304 | follow-up runs |

If a ratio would give a fractional head count, round to the nearest valid count and print
the final parameter count. The vocabulary for training is settled in the training
design; 50,304 is a placeholder.

### Code layout

- `fishgpt/config.py`: a dataclass, the presets, and a check that head counts divide
  evenly. Fields that depend on other fields are computed in `__post_init__`, unlike the
  old `Config.py`.
- `fishgpt/model.py`: the embedding, decoder layers, final norm, output layer and MTP.
  `forward` returns the logits, plus the MTP logits when asked for.
- `fishgpt/layers/norms.py`, `mlp.py`, `attention.py`, `deltanet.py`, `rope.py`: one part
  per file.
- `fishgpt/kernels/gated_delta.py`: three interchangeable versions of the gated delta
  rule with the same inputs and outputs (layout `[batch, time, heads, dim]`):
  `recurrent` (one token at a time; this is the definition), `chunked` (PyTorch,
  64-token chunks, like transformers' `torch_chunk_gated_delta_rule`), and `fla` (calls
  `fla.ops.gated_delta_rule.chunk_gated_delta_rule` when CUDA and the package are both
  available). The default picks `fla` on CUDA when it's installed, and `chunked`
  otherwise.
- `fishgpt/load_qwen.py`: downloads the checkpoint and maps its weights onto our model.
- `fishgpt/generate.py`: cached decoding.
- `tests/`: the checks below.
- `legacy/model.py`, `legacy/Config.py`: the owner's old model, moved and committed for
  reference.
- Attention uses `torch.nn.functional.scaled_dot_product_attention` (causal, grouped-query),
  so CUDA gets the flash backend. Head size 256 is within its limit.

### Generation caches

- Attention layers keep a growing K/V cache, stored after RoPE.
- DeltaNet layers keep the last 3 inputs to the convolution and the `[heads, 128, 128]`
  recurrent state. When generating one token at a time, the recurrent kernel is used.
- A batch of prompts must all be the same length in this version (no padding support).

### Checks (each must pass, and must report its actual numbers)

1. **Kernel agreement (Mac):** `chunked` matches `recurrent` in float64 for random
   inputs. The tests cover lengths 1, 63, 64, 65 and 200, more value heads than key heads,
   and carrying a starting state across calls. Both the outputs and the final states
   must match.
2. **Weight check against Hugging Face (Mac, fp32, CPU):** load Qwen3.5-0.8B into both our
   model and transformers' model, and run a few real text prompts tokenized with Qwen's
   tokenizer. Compare the hidden state after **every** layer and the final logits. Pass:
   differences at the level of float32 rounding, and the same top token at every
   position. Report the largest difference per layer.
   Two traps:
   - Load the reference with `dtype=torch.float32`. The default `"auto"` loads it in bf16.
   - Capture each layer's output with forward hooks on the decoder layers. Don't use
     `output_hidden_states`: transformers replaces its last entry with the output after
     the final norm, so layer 23's raw output isn't in it.
3. **Generation (Mac):** greedy-generate 50 tokens from 3 prompts. Pass: exactly the same
   tokens as transformers.
   **Near-tie rule (checks 2 and 3; our call):** two correct fp32 implementations can pick
   different top tokens when the top two logits are almost equal. A different top token
   counts as a pass only where the reference's gap between its top two logits is below
   1e-4, and every such spot is reported. If generation diverges at such a spot, the
   tokens up to that point must match, and the divergence is reported.
4. **Cache correctness (Mac):** the logits from cached one-token-at-a-time decoding match
   one full forward pass over the same sequence.
5. **MTP (Mac):** with the real weights, measure MTP's loss at predicting token t+2 on
   real text. Try all four combinations of concatenation order (embedding first or
   hidden first) and hidden state (before or after the final norm). Keep the one whose
   loss is clearly the lowest and far below `ln(248320) ≈ 12.4`, and report all four.
   Also confirm from the weight values that the `mtp.*` norms are zero-centred: their
   values should be near 0, not near 1.
6. **Learning sanity (Mac, mps):** preset `fish_s` overfits one small batch, with loss
   near zero within a few hundred steps. Every parameter receives a nonzero gradient.
7. **GPU (Colab: a T4 first, an L4 if needed, never an A100):** run by the owner from
   the notebook. **Claude asks the owner before every GPU session.**
   - flash-linear-attention installs and **runs**. Its kernel matches `chunked` in both
     outputs and gradients, within the tolerance of the precision being tested: fp16 on
     a T4, bf16 on an L4.
   - A `fish_s` forward and backward pass runs on CUDA. Report tokens per second.
   - If the kernel installs but won't compile or run on a T4, or only works in a way
     that doesn't match the bf16 used for A100 training, repeat the check on an L4. An
     fp16-only pass on a T4 is reported as partial.
   - If it won't run on an L4 either, fall back to `chunked` + `torch.compile` and report
     that instead.

### Dependencies

- `requirements.txt` (Mac and Colab): add `safetensors` and `huggingface_hub`.
- On Colab only: `flash-linear-attention`, installed by the notebook when a GPU is present.
- `requirements-dev.txt` (Mac only): `transformers==5.24.1` as the reference, and
  `pytest`.

## Left to the builder

Names inside the package; how the tests are organized; exact numeric tolerances (as long
as the actual numbers are reported); whether to use `torch.compile`; how parameters are grouped in the code; and any detail not pinned
down above that doesn't affect the weight check.

## What the build found (2026-11-27)

- **Checks 1–6 pass on the Mac** (`pytest`, about a minute). **Check 7 passes on a Colab
  T4 in float16 and on a Colab L4 in bfloat16 (2026-11-28).**
  - T4: fla in float32 matches our chunked version to 8e-7–6e-6 for the outputs, the
    memory and all five gradients. That covers uneven heads (4 key / 8 value) and 2,048
    tokens. In float16 the typical error is 1.4e-4–5.6e-4.
  - L4: in bfloat16 the typical error is 2.1e-3–7.3e-3. That is the size bf16 itself costs
    (it keeps 8 significant bits; fp16 keeps 11, so it rounds 8× finer, and the T4's
    float16 errors were 10–15× smaller). fla "in float32" is 4.5e-4–1.7e-3 here, because Triton does float32 matrix
    products in TF32 on Ampere and newer. The check's float32 limit is 5e-3 for that
    reason; a wrong kernel is off by about 1.
  - Speed on the L4, `fish_s`, batch 8 × 1,024 tokens, forward and backward with MTP, no
    optimizer step: fla 13,571 tokens/s (604 ms/step, peak 10.0 GB); our chunked
    PyTorch version 7,222 tokens/s (1,134 ms/step, 14.9 GB). That is roughly a tenth of
    the L4's bf16 matrix throughput: a model this narrow spends much of its time on small
    memory-bound operations.
  - Still open: the A100's speed, for choosing which GPU gives the most tokens per
    compute unit. Only `gpu_check.py speed` is needed there.
  - The first T4 run seemed to show 3–18% gradient errors. That was the check, not the
    kernel: backpropagating a mean over hundreds of thousands of values made the float16
    gradients round towards zero. The check now uses ordinary-sized gradients, as fla's
    own tests do.
  - Kernel agreement: about 1e-15 in float64, for outputs, memory and gradients.
  - Weight check: the worst relative difference in any layer is 3e-6, with the same top
    token at every position.
  - Greedy generation: identical to transformers for all three prompts, with no near-ties
    needed.
  - Cached decoding: matches the full forward pass to 2e-6.
  - fish_s: memorizes one batch in 18 steps.
- **MTP wiring, settled by check 5** over five texts:
  - the embedding goes first in the concatenation;
  - MTP reads the main model's hidden state **after** the final norm (this design's
    pre-norm guess was wrong: loss 2.81 vs 3.72);
  - MTP's norms are zero-centred (2.81 vs 5.01 for plain).
  - The reversed concatenation order scores 16+, worse than chance. The config defaults
    now say so.
- **The short convolution is computed as four multiply-adds off CUDA.** PyTorch's
  one-filter-per-channel convolution runs channel by channel on a Mac CPU, at about 10 s
  per generated token. CUDA keeps `F.conv1d`. The generation check swaps the same sum
  into the reference too, but the layer-by-layer check runs transformers untouched.
- **Norms compute in at least float32** (float64 stays float64). This is identical to Qwen
  for fp32 and bf16, and keeps the float64 tests strict: an earlier version cast down to
  float32 and hid rounding.
- **The loss is computed in chunks of 4,096 tokens.** The T4 speed test ran out of memory
  in the loss: batch 8 × 1,024 tokens × 50,304 vocabulary is 1.6 GB of float32 scores per
  head, with more copies kept for the backward pass, all done twice because of MTP.
  `FishGPT.loss` now computes it a chunk at a time and recomputes each chunk's scores
  during the backward pass. The result is identical: loss difference 0 and gradients
  within 5e-17 in float64. Before the change, the T4 crashed in the loss with over 11 GB
  already in use; after it, the whole step at batch 8 peaks at 10.0 GB (L4, fla).
- **Layout:** all layers are in one file, `fishgpt/layers.py`, not a `layers/` folder.
- **The GPU kernel comes from the `fla-core` package (0.6.0).** The full
  `flash-linear-attention` package would also pin a transformers version.
- **Sizes:** `fish_s` 88.1M + 5.1M MTP, `fish_m` 226.3M + 11.7M MTP. `fish_m` is larger
  than the earlier ~180M estimate because the DeltaNet heads keep Qwen's 128 size.

## Next, after this is built

The training design: data, tokenizer, Muon for the weight matrices with AdamW for
everything else, schedule, checkpoints to Drive, and the first `fish_s` run on Colab.
After that: our own Triton gated-delta kernel, and the hyper-connections experiment.
Optional, any time: build `ColumnParallelLinear` / `RowParallelLinear` as a standalone
exercise on one feed-forward block, with two processes on the Mac, kept out of the model.
