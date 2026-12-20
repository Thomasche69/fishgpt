# fishgpt

A small transformer language model, trained from scratch.

## On the Mac (for writing code and quick tests)

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python check_env.py
```

Torch trains on the Mac's GPU (`mps`), which is enough to check that the code
runs before spending Colab time.

## The model

`fishgpt/` is the Qwen3.5-0.8B language model design built from scratch: 3 Gated
DeltaNet layers for every gated attention layer, plus a multi-token-prediction head.
The design and what the build found are in
`docs/superpowers/specs/2026-11-27-fishgpt-architecture-design.md`.

```python
from fishgpt import FishGPT, fish_s, describe
model = FishGPT(fish_s())   # 87.5M parameters; fish_m() is 225.4M; fish_l() is 465.4M; qwen35_08b() is Qwen's exact shape
print(describe(model))
```

To run the checks (about a minute; downloads Qwen3.5-0.8B's 1.75 GB of weights the first
time to compare against Hugging Face's implementation):

```sh
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest              # everything
.venv/bin/python -m pytest -m "not slow" # the quick ones only
```

The GPU kernel check (`gpu_check.py`) runs on Colab, from the check-7 cell of `colab.ipynb`.

## The training data

`fishgpt/data/` prepares about 4.4B tokens of FineWeb-Edu and Cosmopedia for pretraining and
smol-smoltalk for the chat stage, tokenized with SmolLM's tokenizer, shuffled, and stored in
a private Hugging Face dataset. It runs once, on Colab's CPU runtime, with `prepare_data.py`
(the "Prepare the data" cells of `colab.ipynb`); training runs then just download the
finished files. The design is in `docs/superpowers/specs/2026-11-30-fishgpt-data-design.md`.

## Training

`fishgpt/train/` is the training process, and `train.py` is the command that runs it (on
Colab, from the "Train" cells of `colab.ipynb`):

```sh
python -u train.py pretrain --model fish_s --mirror
python -u train.py chat --model fish_s --init-from runs/pretrain-fish_s/final.pt --mirror
python train.py --help    # every setting has a flag
```

- **Optimizers:** PyTorch's Muon for the hidden weight matrices; AdamW for the embedding, the
  DeltaNet gate projections and the 1-D weights. Both share one learning rate, because Muon's
  updates are scaled to match AdamW's. Weight decay is 0.1, on matrices only. The learning
  rate warms up, stays flat, and decays to 0 over the last 20% of steps.
- **Batches:** rows of 2,048 tokens, about 0.5M tokens per optimizer step (gradient
  accumulation makes up whatever the GPU can't hold at once), bf16 on the GPU. Chat batches
  pack whole conversations into rows and learn only from the assistant's replies.
- **Checkpoints:** every 30 minutes, the whole state: weights, optimizers, the position in the
  data and the random state. A resumed run continues exactly as if it had never stopped.
  Settings that would change the result can't change on resume. With `--mirror`, the newest
  checkpoint is also kept in the dataset repo under `runs/<run>/`, so a new machine can carry on.
- **Speed and cost** (measured on a Colab L4, 2026-12-10, `fish_s`): 30,600 tokens/s with the
  loss compiled (on by default with a GPU; 16,500 without), micro-batch 8, 10 GB of the L4's
  24 GB. Pretraining's 4.44B tokens take about 40 hours (about 110 compute units at 2.73 an
  hour), the chat stage's 2 epochs about 7.5 hours (about 20 units). No Colab session lasts
  40 hours, so expect to rerun the training cell a few times; each run carries on from the mirror.
- **Output** (in `runs/<run>/`): `train.log`, `metrics.jsonl` (loss, learning rate, gradient
  norm, speed, eval loss), `loss.png` (train and val loss, redrawn as it trains) and, at the
  end, `final.pt` with the weights. Each evaluation also prints a few sample continuations.
  To draw the chart again from a run's metrics: `python -m fishgpt.train.plot runs/<run>`.

## Mixture of experts

A mixture of experts (MoE) swaps each layer's feed-forward block for 64 small ones, the
experts. A router picks 4 for each token, and a shared expert that every token uses runs
beside them. The model holds a lot of weights, but each token only uses a few, so it can learn
more per unit of compute. `fish_s` and `fish_m` stay as they were (the old dense presets and
their checkpoints are unchanged); the MoE presets are added beside them. The block is in
`fishgpt/moe.py` and copies transformers' `Qwen3_5MoeSparseMoeBlock`.

| preset | experts | total parameters | active per token |
|---|---|---|---|
| `fish_s_moe` | 64 × 352 wide, 4 per token, shared 352 | 476.6M | 87.3M |
| `fish_m_moe` | 64 × 544 wide, 4 per token, shared 544 | 1,430.6M | 227.4M |

(Sizes without the MTP head, measured from the code. For comparison `fish_s` is 87.5M and
`fish_m` is 225.4M.) On a GPU with compute capability 8.0 or later (A100, L4, H100) in bf16
the experts run as two grouped matrix multiplications, which `torch.compile` keeps as one
graph; everywhere else (the Mac, a T4) they run as a loop with the same result. A small loss
keeps the router from favouring a few experts. The expert weights train with `BatchedMuon`
(`fishgpt/train/batched_muon.py`), which does what PyTorch's Muon does, matrix by matrix, but
in one batch.

**The pilot** decides whether the main run is `fish_m_moe` or dense `fish_m`. It runs from the
"Pilot: dense vs MoE" cells of `colab.ipynb`, on an H100 you start yourself (about 30 compute
units, about 1.5 hours):

1. `python gpu_check.py 8` checks that the grouped expert kernels match the loop in bf16, that
   they compile as one graph, and that an expert that gets no tokens gets no gradient; then a
   small MoE model trains one compiled step with all three optimizers and decodes a few tokens.
2. Four 6-minute speed tests (`fish_m_moe` first, then `fish_s_moe`, `fish_m`, `fish_s`;
   micro-batch 16) measure tokens per second and memory. They run once; the numbers are saved,
   with the GPU and commit they came from.
3. You type the GPU's units per hour (Colab's Resources panel). `pilot_report.py lengths`
   makes the dense pilot 0.5B tokens, or shorter if both runs together would cost more than 25
   units; under 0.3B tokens it stops and shows the numbers for you to decide.
4. The dense pilot trains `fish_s` for that many tokens (`--tokens`), then the MoE pilot
   trains `fish_s_moe` for the same GPU time, on the same data order and schedule shape.
5. `pilot_report.py verdict` prints the numbers and draws both validation curves. It refuses
   to judge until both runs have reached their planned lengths.

The MoE passes only if all three hold: (1) its final validation loss is at least 0.03 below
the dense pilot's; (2) `fish_m_moe` runs at least 70% as fast as `fish_m`; (3) every expert
stays in use, meaning the mean of `expert_min_share` over the last 10% of the MoE pilot's log
is at least 0.25. The report prints each criterion with pass or fail, the overall verdict
(otherwise, fall back to dense `fish_m`), and what the main run's 550 units would buy for each
model, from the measured speeds. `chat.py` works with an MoE checkpoint too; the Mac runs the
loop path. The design is in `docs/superpowers/specs/2026-12-13-moe-pilot-design.md`.

## Chatting with the model

`chat.py` opens a chat page in your browser for talking to the trained model, on the Mac,
with no GPU needed:

1. Download `final.pt` from your dataset repo on Hugging Face: *Files and versions → runs →
   chat-fish_s*, then the download icon on the `final.pt` row (about 350 MB; dragging the name
   only makes a text clipping). Save it as `runs/chat-fish_s/final.pt` here (git ignores it).
2. Run `.venv/bin/python chat.py` (or `chat.py path/to/final.pt`). The page opens at
   http://127.0.0.1:7860, or the next free port. Ctrl-C stops it.

- **Settings** (under the chat): a system prompt (empty by default, as in training);
  temperature (0.7; 0 always picks the most likely token, like the training samples, and
  higher is more varied); top-p (0.9: sample only from the most likely tokens that add up to
  that share); the longest reply (256 tokens).
- **The window:** the model trained on 2,048-token rows, so the oldest turns are dropped to
  keep the chat plus the reply inside that. The system prompt always stays.
- **Local only:** the page listens on 127.0.0.1, never makes a public link, and sends no
  usage reports.
- **Speed** (M4 Pro, `fish_s`, 2026-12-13): about 80–95 tokens/s on the Mac's GPU (`mps`,
  the default) and 57 on the CPU (`--device cpu`), with the same tokens out.
- **On Colab:** the "Chat with the model" cell at the end of `colab.ipynb` is the same chat as
  plain text.

The core (loading, prompts in the training format, the window, streaming) is
`fishgpt/chatbot.py`; the design is in
`docs/superpowers/specs/2026-12-13-chat-interface-design.md`.

## On Colab (for real training runs)

Open `colab.ipynb` in Colab, choosing it from the GitHub tab with *Include
private repos* ticked, or open it in VS Code with the Colab extension. Then run
the cells in order. The notebook clones this repo, installs the libraries,
checks the GPU and, if you want, connects Google Drive. The Colab machine is
wiped when it disconnects, so training keeps its checkpoints in the dataset repo
on Hugging Face (`--mirror`).

After pushing new code from the Mac, run the clone cell again; on a second run
it pulls instead.
