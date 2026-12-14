# Mixture of experts, and a pilot that decides whether to use it

2026-12-13. Approved in conversation by the owner ("approve let's go"); calls marked
*(my call)* were made by the designer and are open to correction.

## Why

The owner has about 800 Colab compute units left and wants a much bigger next model. A
dense model can't grow much on that budget: pretraining costs roughly parameters × tokens,
and ~550–600 units buys dense `fish_m` (225M) on ~9B tokens. A mixture of experts (MoE)
has many parameters but uses only a few per token, so it costs about the same per token as
`fish_m` while holding ~1.43B parameters. Qwen's own hybrid models of fishgpt's design
(Qwen3-Next, the larger Qwen3.5 models) are MoE, and OLMoE reports MoE training about 2×
faster than a dense model with the same active parameters.

MoE runs can fail in ways dense runs don't (experts going unused, loss spikes, slow
kernels), and 800 units buys one real attempt at the big run. So before that run, a pilot
of ~30 units compares a small dense model with a small MoE at equal GPU time. If the MoE
doesn't clearly win, the owner falls back to dense `fish_m`, which ~765 remaining units
still cover.

This reverses one line of the architecture design (2026-11-27), which listed MoE as out of
scope. It is reversed on purpose; nothing else in that design changes.

## Goals

- An MoE option in fishgpt that copies Qwen3.5's MoE block exactly (transformers'
  `Qwen3_5MoeSparseMoeBlock`), checked number-for-number against it.
- MoE models train with the existing process (Muon + AdamW, checkpoints, mirror, chat
  stage) and chat on the Mac with the existing `chat.py`.
- A pilot on one Colab H100 that ends with a printed pass/fail verdict on the three
  criteria below.

## Non-goals

- The main MoE run, the extra pretraining data it needs (~9B tokens in all), and the MoE
  chat stage. They come after a pass, as their own step.
- Multi-GPU or expert parallelism; capacity limits or token dropping (every token reaches
  its experts, as in Qwen); DeepSeek-V3's bias-based balancing; MoE in the MTP head (MTP
  stays off).

## Anti-goals (a failure even if it runs)

- Any change to what dense models compute, or to loading existing checkpoints:
  `runs/chat-fish_s/final.pt` must still load and chat, and every existing test must pass.
- A pilot that isn't a fair comparison: different data, schedule, settings or GPU time.
- Spending much more than ~30–35 units before the verdict.

## Constraints

- One GPU per run. Tests run on the Mac's CPU (Apple GPU not required).
- The owner starts every Colab GPU session; nothing here starts one.
- torch ≥ 2.9 (Colab ships its own; the Mac has 2.15). `torch.nn.functional.grouped_mm`
  needs bf16 on a CUDA GPU of compute capability ≥ 8.0, which covers Colab's L4, A100,
  H100 and G4.
- PyTorch's `torch.optim.Muon` accepts only 2-D parameters.
- The notebook clones the `training` branch, so the pilot needs this work pushed first.
- The pilot and the main run use an H100. Fallbacks for the main run: an 80 GB A100 or a
  G4. `fish_m_moe` (~18 GB of weights, gradients and optimizer state before activations)
  doesn't fit an L4 or a 40 GB A100 at a useful micro-batch. If the main run ends up on a
  different GPU from the pilot, the `fish_m` and `fish_m_moe` speed tests are repeated on
  that GPU before it starts.

## Approaches considered

1. **Copy Qwen3.5's MoE block exactly** — softmax router, top-k, shared expert behind a
   sigmoid gate, experts stored as stacked 3-D weights, Switch-style balancing loss.
   **Chosen** by the owner. It matches the lineage fishgpt already copies, and transformers
   provides a reference to check against.
2. DeepSeek-V3-style routing with bias-based balancing (no balancing loss). Rejected: the
   per-expert biases are running state that must survive gradient accumulation,
   `torch.compile` and checkpoints, with no reference to check against; too many moving
   parts for a one-attempt budget.
3. An external MoE library (MegaBlocks, ScatterMoE). Rejected: an install risk on Colab,
   tied to specific CUDA/Triton versions, and it still leaves Muon unsolved.

## The design

### Settings and presets

New `FishConfig` fields, with transformers' Qwen3.5-MoE names:

| Field | Meaning | Default |
|---|---|---|
| `num_experts` | routed experts per layer; 0 means a dense feed-forward block | 0 |
| `num_experts_per_tok` | experts each token is sent to | 4 |
| `moe_intermediate_size` | width of each routed expert | 0 |
| `shared_expert_intermediate_size` | width of the always-on shared expert | 0 |
| `router_aux_loss_coef` | weight of the balancing loss | 0.01 |

The default of 0 experts keeps every existing config and checkpoint dense and unchanged. A
saved `model_config` without these fields means a dense model with the defaults, both
when loading and when `train.py` compares a checkpoint's settings on resume.
When `num_experts > 0`, every layer's feed-forward block is an MoE block (as in
Qwen3.5-MoE) and `intermediate_size` is unused. Config checks reject top-k > experts and
widths ≤ 0.

Presets, each "the dense preset plus MoE": 64 experts, 4 routed + 1 shared per token, and
expert and shared-expert width = the dense feed-forward width ÷ 5, rounded to a multiple
of 32 *(my call: keeps active compute equal to the dense preset)*.

| Preset | Width × layers | Expert width | Total | Active per token | Dense twin |
|---|---|---|---|---|---|
| `fish_s_moe` (pilot) | 512 × 12 | 352 | ~0.48B | ~87M | `fish_s`, 87.5M |
| `fish_m_moe` (main run) | 768 × 16 | 544 | ~1.43B | ~227M | `fish_m`, 225.4M |

Both go in `fishgpt/config.py`'s `PRESETS` and in `train.py`'s `--model` choices.

### The MoE block

Same maths, parameter names and weight layout as transformers'
`Qwen3_5MoeSparseMoeBlock` (transformers 5.24.1, `models/qwen3_5_moe`), so weights copy
across one-to-one:

- `gate.weight` `(E, d)`: router scores `x @ W.T`, softmax over all experts in fp32,
  top-k, the k weights renormalised to sum to 1.
- `experts.gate_up_proj` `(E, 2f, d)` and `experts.down_proj` `(E, d, f)`: expert *e*
  computes `down_e(silu(gate_e(x)) * up_e(x))`, where `gate_e`/`up_e` are the first and
  second halves of `gate_up_proj[e]`. Its output is scaled by its routing weight and the
  k outputs are summed.
- `shared_expert`: a `SwiGLU` of width `shared_expert_intermediate_size`, its output
  multiplied by `sigmoid(shared_expert_gate(x))` (`nn.Linear(d, 1)`), then added.
- Starting weights: all of the above `normal(0, initializer_range)`, like every other
  matrix. (transformers' zero router is only a placeholder before its own init.)

Two implementations of the routed experts, chosen per call:

- **Grouped** (CUDA, bf16): sort the token copies by expert, build int32 end offsets per
  expert, then two `grouped_mm` calls (gate+up, then down), scale by routing weights and
  `index_add_` back. No host round-trips (no `.item()`/`.tolist()`), so `torch.compile`
  can keep one graph.
- **Loop** (CPU, Apple GPU, fp32): one matmul per expert that received tokens, as in
  transformers' eager version. Used for tests and for chat on the Mac.

The two must agree; on the GPU that's the new check 8 (below).

### The balancing loss

Switch Transformer's loss, **per layer**: for each MoE layer, number of experts × Σ over
experts of *fraction of that layer's token copies routed to it* × *that layer's mean router
probability for it*, which is transformers' `load_balancing_loss_func` applied to that
layer's router scores alone. The balancing loss is the mean over layers. No attention mask
(pretraining and chat rows are packed, without padding). `model.loss` adds
`router_aux_loss_coef ×` it to the total and reports it as `parts["balance"]`.

*(my call)* transformers' function, given all layers at once, pools expert *e*'s counts and
probabilities across layers before multiplying, so each router is pushed by the pooled load
of an expert number rather than by its own layer's balance; experts in different layers are
unrelated. Per-layer balancing averaged over layers is what Switch Transformer and OLMoE
(through MegaBlocks) use, and the weight 0.01 comes from OLMoE's ablations with that form.
(Qwen uses 0.001 with the pooled form.)

`model.loss` also returns `parts["expert_counts"]`, a detached `(layers, E)` tensor of how
many token copies each expert received. Statistics flow out through the return value, not
module side effects, so they survive `torch.compile`.

### Optimizers

- Stacked expert weights (3-D) go to a new **batched Muon** that applies PyTorch Muon's
  exact update (Nesterov momentum, its Newton–Schulz coefficients and step count, eps,
  Moonlight's `match_rms_adamw` scaling, decoupled weight decay) to each expert matrix
  separately. `gate_up_proj` counts as two matrices per expert (gate and up), just as a
  dense block's `gate_proj` and `up_proj` are separate. A test checks it against
  `torch.optim.Muon` run on each matrix alone.
- The router (`gate.weight`) and `shared_expert_gate` go to AdamW with weight decay
  *(my call: small gating matrices, like the DeltaNet gate projections already on AdamW;
  Muon would turn a 1 × d matrix into a unit vector)*. The shared expert's three
  matrices are ordinary `nn.Linear`s and stay on Muon.
- The batched Muon exists only when the model has expert weights, so dense runs keep
  exactly two optimizers and old checkpoints resume unchanged. Same learning rate,
  schedule and weight decay for all three.

### Logging

Each logged step adds to `metrics.jsonl` and the log line:

- `balance_loss`: the balancing loss, before its weight.
- `expert_min_share`, `expert_max_share`: for each (layer, expert) pair, the token copies
  it received since the previous log line divided by its fair share (that layer's copies
  ÷ E); then the minimum and maximum over all layers × experts (12 × 64 for `fish_s_moe`).
- `memory_gb`: peak GPU memory so far (`torch.cuda.max_memory_allocated`), for every
  model, to choose the micro-batch.

Dense runs log only `memory_gb` of these.

### Chat and generation

The feed-forward block keeps no state between tokens, so `FishCache`, `generate`,
`stream`, `chatbot.py` and `chat.py` work unchanged; on the Mac the loop implementation
runs. `describe()` and the chat page's description show total and active parameters for
an MoE model ("1.43B parameters, 227M active per token").

### GPU check 8

`gpu_check.py` gains check 8: on the GPU, for a `fish_s_moe`-sized block, the grouped and
loop implementations agree in bf16 on the output and on the gradients of the input and of
every weight, within stated tolerances. It prints pass or fail like check 7. A notebook
cell runs it.

### The pilot

New notebook section "Pilot: dense vs MoE", for an H100 runtime (an A100 works, slower).
After the clone, install, setup and fla cells:

1. **Check 8** (~1 minute).
2. **Speed tests**: `train.py pretrain` for each of `fish_s`, `fish_s_moe`, `fish_m`,
   `fish_m_moe`, with `--max-minutes 6`, `--micro-batch 16`, a throwaway run name and no
   mirror. Their tokens/s and `memory_gb` are kept in a small file (`runs/pilot/speeds.json`,
   also copied to the dataset repo) that the later cells and the report read *(my call:
   reuses the real training path instead of a separate benchmark)*.
   **Every speed test and both pilot runs use micro-batch 16** *(my call: the MoE's speed
   depends on micro-batch far more than the dense model's, since each expert gets more
   tokens per call, so the speed ratio is only valid at the micro-batch the pilot uses; 16
   fits all four models on an 80 GB GPU)*.
3. **Pilot length, from the budget** *(my call)*: the owner types the H100's units/hour
   from Colab's Resources panel into the notebook. The dense pilot's length is 0.5B
   tokens, unless the two runs together would cost more than ~25 units at the measured
   speeds; then it's the length that fits 25 units. If that's under 0.3B tokens, the
   notebook stops and prints the numbers for the owner to decide. Both lengths are saved
   (`runs/pilot/lengths.json`, also in the dataset repo) and reused if a cell is run again
   after a disconnect, so a resumed pilot keeps its settings.
4. **Dense pilot**: `fish_s` for that length, `--tokens <length> --run pilot-dense
   --micro-batch 16 --mirror`. `train.py` gains a `--tokens` setting: train on this many
   tokens (whole steps) instead of `--epochs` passes over the data, with the same warmup
   and decay schedule fitted to that length *(my call: simpler and safer than converting
   to epochs in the notebook)*.
5. **MoE pilot**: `fish_s_moe` for the same GPU time: `--tokens` = the dense length ×
   (`fish_s_moe` tokens/s ÷ `fish_s` tokens/s), `--run pilot-moe --micro-batch 16
   --mirror`. Same seed, data order, learning rate, schedule shape and micro-batch, so the
   MoE sees a prefix of the same tokens.
6. **Report**: `python pilot_report.py` prints the numbers, each criterion with pass or
   fail, the overall verdict, and draws both validation curves against training minutes
   in `pilot.png`. Given the units/hour, it also projects the main run: how many tokens
   ~550 units buys for `fish_m_moe` and for `fish_m` at the measured speeds.

**The MoE passes only if all three hold:**

1. Its final validation loss is at least 0.03 below the dense pilot's.
2. `fish_m_moe` runs at least 70% as fast as `fish_m` (tokens/s in the speed tests).
3. Every expert stays in use: the mean of `expert_min_share` (the quietest of all
   layer × expert pairs) over the last 10% of the MoE pilot's log lines is at least 0.25.

Otherwise the report says to fall back to dense `fish_m`.

Expected cost: about 30 units (≈ 5 for check 8 and speed tests, ≈ 25 for the two runs),
about 1.5 hours on an H100. The H100's unit rate isn't published; Colab's Resources panel
shows it once connected.

### Documentation

README: a short "Mixture of experts" section (what it is, the presets, the pilot, the
report). The architecture design gets a one-line note pointing here.

## How it's proven

- The MoE block matches transformers' `Qwen3_5MoeSparseMoeBlock` given the same weights
  (fp32, CPU): output and router choices. Each layer's balancing loss matches
  `load_balancing_loss_func` applied to that layer alone, and the total is their mean.
- The grouped implementation's bookkeeping (sorting, offsets, scatter) matches the loop on
  CPU through a stand-in for `grouped_mm`; the real kernel is check 8 on the GPU.
- Batched Muon matches `torch.optim.Muon` matrix by matrix over several steps, with
  weight decay and a changing learning rate.
- The optimizer split puts expert weights in batched Muon and the router and shared gate
  in AdamW; dense models' split is unchanged.
- A tiny MoE model trains a few steps on CPU (loss falls, the new metrics are logged), and
  a checkpoint resumes exactly, with three optimizers.
- MoE generation: `stream` equals `generate`, and cached decoding equals recomputing.
- Dense models compute exactly what they did; `runs/chat-fish_s/final.pt` still loads;
  every existing test passes.
- `pilot_report.py`'s verdict on synthetic metrics: each criterion passing and failing.

## Risks

- `torch.compile` may not handle the grouped path (it needs `grouped_mm`'s compile
  support in Colab's torch). The speed tests show it; the fallback is running the MoE
  uncompiled, which criterion 2 then judges.
- The router may still starve experts despite the balancing loss; criterion 3 catches it.
- MoE runs can spike; the pilot is short and the log shows it.

## Left to the builder

Names of internal helpers; the stand-in for `grouped_mm` in tests; the tolerances for
check 8 and the reference test; the exact report and log formatting; how the notebook
computes `--epochs`; the order of the work.
