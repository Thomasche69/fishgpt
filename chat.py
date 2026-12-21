"""Chat with a trained fishgpt in your browser, on this computer only.

    .venv/bin/python chat.py                          # runs/chat-fish_s/final.pt
    .venv/bin/python chat.py path/to/final.pt --device cpu --port 7861

The page opens at http://127.0.0.1:7860 (or the next free port). It listens on this computer
only and never makes a public link. Stop it with Ctrl-C.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # set before gradio loads: no usage reports

import gradio as gr  # noqa: E402
import torch  # noqa: E402

from fishgpt.chatbot import TooLong, load, reply  # noqa: E402
from fishgpt.data.tokenizer import encode  # noqa: E402

DEFAULT_WEIGHTS = "runs/chat-fish_s/final.pt"
# Starts every message the page writes itself (not the model). Such messages, and the turn
# that caused them, are left out of what the model sees on later turns.
NOTICE = "\u26a0 "
MISSING = """No weights at {path}.
Download final.pt from your dataset repo on Hugging Face: Files and versions -> runs -> chat-fish_s,
then the download icon on the final.pt row (about 350 MB). Save it as {default} in this folder,
or pass its path: .venv/bin/python chat.py path/to/final.pt"""


def default_device() -> str:
    """The Mac's GPU when there is one: measured 2026-12-13 on an M4 Pro with fish_s, about
    80-95 tokens/s against 57 on the CPU, with the same tokens out."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def history_messages(history: list) -> list[dict]:
    """Gradio's chat history as the model should see it: whole user/assistant turns, text only,
    alternating as in training. A turn is left out when either side is empty or the reply is
    one of the page's own notices (a refused message, an error)."""
    turns = []  # [user text, reply text]
    for m in history:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
        if role == "user":
            turns.append([_text(content), ""])
        elif role == "assistant" and turns:
            turns[-1][1] += _text(content)
    messages = []
    for user, answer in turns:
        if user.strip() and answer.strip() and not answer.startswith(NOTICE):
            messages += [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
    return messages


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):  # a text part, or a file (which has no text)
        return content.get("text") or ""
    if isinstance(content, (list, tuple)):
        return "".join(_text(part) for part in content)
    return ""


def make_respond(model) -> Callable[[str, list, str, float, float, int], Iterator[str]]:
    """The page's answer function: the new message, the history, then the settings."""

    def respond(message: str, history: list, system: str, temperature: float, top_p: float,
                max_new_tokens: int) -> Iterator[str]:
        if not message.strip():
            yield NOTICE + "Type a message first."
            return
        messages = [{"role": "system", "content": system.strip()}] if system and system.strip() else []
        messages += history_messages(history) + [{"role": "user", "content": message}]
        try:
            yield from reply(model, messages, temperature=float(temperature), top_p=float(top_p),
                             max_new_tokens=int(max_new_tokens))
        except TooLong as e:
            yield NOTICE + str(e)
        except Exception as e:  # answered, so the page stays usable (an uncaught error freezes it)
            traceback.print_exc()
            yield NOTICE + f"Something went wrong ({type(e).__name__}); the details are in the terminal."

    return respond


def describe(model, info: dict) -> str:
    stage, step, loss = info.get("stage"), info.get("step"), info.get("eval_loss")
    params = sum(p.numel() for p in model.parameters())
    active = model.num_active_params(include_mtp=True)  # below params for a mixture of experts
    size = f"{params / 1e6:.1f}M parameters" + (f", {active / 1e6:.1f}M active per token" if active < params else "")
    facts = [size, f"{stage or 'unknown'} stage"]
    facts += [f"step {step:,}"] if step is not None else []
    facts += [f"val loss {loss:.3f}"] if loss is not None else []
    text = " · ".join(facts) + " · runs only on this computer"
    if stage not in ("chat", "align"):
        text += (f"\n\n**Warning:** this file holds the {stage or 'unknown'}-stage model, not the chat model. "
                 "It continues text instead of answering, so replies won't follow the chat format.")
    return text


def build_app(model, info: dict) -> gr.ChatInterface:
    return gr.ChatInterface(
        make_respond(model),
        title="fishgpt",
        description=describe(model, info),
        additional_inputs=[
            gr.Textbox(label="System prompt", placeholder="none (as in training)"),
            gr.Slider(0, 1.5, value=0.7, step=0.05, label="Temperature",
                      info="0 always picks the most likely token; higher is more varied"),
            gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p",
                      info="sample only from the most likely tokens that add up to this share"),
            gr.Slider(16, 1024, value=256, step=16, label="Longest reply (tokens)"),
        ],
        additional_inputs_accordion=gr.Accordion("Settings", open=False),
        analytics_enabled=False,
        fill_height=True,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Chat with a trained fishgpt in your browser, on this computer only.")
    p.add_argument("weights", nargs="?", default=DEFAULT_WEIGHTS, help=f"a final.pt (default {DEFAULT_WEIGHTS})")
    p.add_argument("--device", help=f"cpu or mps (default {default_device()}, the faster one on the Mac)")
    p.add_argument("--port", type=int, help="default 7860, or the next free port")
    args = p.parse_args(argv)

    path = Path(args.weights)
    if not path.is_file():
        print(MISSING.format(path=path, default=DEFAULT_WEIGHTS))
        return 2
    device = torch.device(args.device or default_device())
    try:
        model, info = load(path, device)
    except Exception as e:  # torch.load fails in many ways on a file that isn't one (IndexError, EOFError, ...)
        print(f"Stopped: couldn't read {path} as a fishgpt final.pt ({type(e).__name__}: {e}). "
              "Is the download complete? The chat model's file is about 350 MB.")
        return 1
    try:
        encode(["hi"])  # load the tokenizer now, so a problem shows here and not at the first message
    except Exception as e:
        print(f"Stopped: couldn't load the tokenizer ({type(e).__name__}: {e}). "
              "The first run needs the internet to fetch it from Hugging Face.")
        return 1
    if info["stage"] not in ("chat", "align"):
        print(f"Warning: {path} holds the {info['stage'] or 'unknown'}-stage model, not the chat model; "
              "its replies won't follow the chat format.")
    print(f"fishgpt from {path} on {device}. Opening http://127.0.0.1 in your browser; Ctrl-C stops it.")
    build_app(model, info).launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
