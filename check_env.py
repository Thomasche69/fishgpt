"""Check that this machine can train fishgpt.

Run with `python check_env.py`, on the Mac or on Colab. It prints the
library versions, which device torch will train on, and runs one small
matrix multiply on that device to prove it works.
"""

import importlib
import platform
import sys

import torch


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    print(f"python      {platform.python_version()}  ({sys.executable})")
    print(f"torch       {torch.__version__}")
    for name in ["numpy", "tiktoken", "datasets", "tqdm", "matplotlib"]:
        module = importlib.import_module(name)
        print(f"{name:<11} {getattr(module, '__version__', '?')}")

    device = pick_device()
    print(f"\ndevice      {device}")
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"gpu         {props.name}, {props.total_memory / 1e9:.0f} GB")
        print(f"bf16        {torch.cuda.is_bf16_supported()}")

    a = torch.randn(1024, 1024, device=device)
    b = torch.randn(1024, 1024, device=device)
    c = a @ b
    expected = (a.cpu() @ b.cpu()).to(device)
    ok = torch.allclose(c, expected, atol=1e-2, rtol=1e-3)
    print(f"matmul test {'ok' if ok else 'MISMATCH'}")

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode("hello fish")
    print(f"tokenizer   'hello fish' -> {tokens} -> {enc.decode(tokens)!r}")


if __name__ == "__main__":
    main()
