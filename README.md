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

`fishgpt/data/` prepares about 4.9B tokens of FineWeb-Edu and Cosmopedia for pretraining and
smol-smoltalk for the chat stage, tokenized with SmolLM's tokenizer, shuffled, and stored in
a private Hugging Face dataset. It runs once, on Colab's CPU runtime, with `prepare_data.py`
(the "Prepare the data" cells of `colab.ipynb`); training runs then just download the
finished files. The design is in `docs/superpowers/specs/2026-11-30-fishgpt-data-design.md`.

## On Colab (for real training runs)

Open `colab.ipynb` in Colab, choosing it from the GitHub tab with *Include
private repos* ticked, or open it in VS Code with the Colab extension. Then run
the cells in order. The notebook clones this repo, installs the libraries,
checks the GPU and connects Google Drive. Checkpoints are saved to
`MyDrive/fishgpt/checkpoints` because the Colab machine is wiped when it
disconnects.

After pushing new code from the Mac, run the clone cell again; on a second run
it pulls instead.
