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

## On Colab (for real training runs)

Open `colab.ipynb` in Colab, choosing it from the GitHub tab with *Include
private repos* ticked, or open it in VS Code with the Colab extension. Then run
the cells in order. The notebook clones this repo, installs the libraries,
checks the GPU and connects Google Drive. Checkpoints are saved to
`MyDrive/fishgpt/checkpoints` because the Colab machine is wiped when it
disconnects.

After pushing new code from the Mac, run the clone cell again; on a second run
it pulls instead.
