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
model = FishGPT(fish_s())   # 87.5M parameters; fish_m() is 225.4M; qwen35_08b() is Qwen's exact shape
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

## On Colab (for real training runs)

Open `colab.ipynb` in Colab, choosing it from the GitHub tab with *Include
private repos* ticked, or open it in VS Code with the Colab extension. Then run
the cells in order. The notebook clones this repo, installs the libraries,
checks the GPU and, if you want, connects Google Drive. The Colab machine is
wiped when it disconnects, so training keeps its checkpoints in the dataset repo
on Hugging Face (`--mirror`).

After pushing new code from the Mac, run the clone cell again; on a second run
it pulls instead.
