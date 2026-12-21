"""Chatting with a trained fishgpt: load final.pt, build prompts the way the chat stage's data
was rendered, keep the chat inside the window the model was trained on, and stream replies.

No interface lives here: chat.py (the browser page) and the Colab cell both use these.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch

from .config import FishConfig
from .data.tokenizer import IM_END_ID, IM_START_ID, decode, encode
from .generate import stream
from .model import FishGPT

CONTEXT = 2048  # the chat stage trained on rows of this many tokens


class TooLong(ValueError):
    """Even the newest message alone doesn't leave room for a reply."""


def load(path: str | Path, device: str | torch.device = "cpu") -> tuple[FishGPT, dict]:
    """The model saved in a final.pt (its settings are stored beside the weights), ready to generate.

    Also returns where it came from: the training stage, the step and the last eval loss.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)  # a downloaded file: data only
    model = FishGPT(FishConfig(**saved["model_config"]))
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    info = {"stage": (saved.get("train_config") or {}).get("stage"), "step": saved.get("step"),
            "eval_loss": saved.get("eval_loss")}
    return model, info


def prompt_ids(messages: list[dict]) -> list[int]:
    """The chat so far, then the start of the assistant's reply, token for token as
    fishgpt.data.chat.render encodes conversations for training."""
    *pieces, newline, header = encode([f"{m['role']}\n{m['content'] or ''}" for m in messages] + ["\n", "assistant\n"])
    ids = []
    for piece in pieces:
        ids += [IM_START_ID, *piece, IM_END_ID, *newline]
    return ids + [IM_START_ID, *header]


def fit(messages: list[dict], max_new_tokens: int, context: int = CONTEXT) -> list[dict]:
    """Drop the oldest turns until the prompt plus the longest reply fits in `context` tokens.

    A leading system message always stays, and what's left starts with a user turn.
    """
    system = list(messages[:1]) if messages and messages[0]["role"] == "system" else []
    rest = list(messages[len(system):])
    while len(prompt_ids(system + rest)) + max_new_tokens > context:
        if len(rest) <= 1:
            raise TooLong(f"That message is too long for fishgpt's {context:,}-token window.")
        rest.pop(0)
    while len(rest) > 1 and rest[0]["role"] != "user":
        rest.pop(0)
    return system + rest


def reply(model: FishGPT, messages: list[dict], temperature: float = 0.7, top_p: float = 0.9,
          max_new_tokens: int = 256, generator: torch.Generator | None = None,
          context: int = CONTEXT) -> Iterator[str]:
    """The assistant's answer to the chat so far, as it is generated: each item is the whole
    reply up to now. A character spread over several tokens (an emoji, most non-Latin
    letters) only shows once it is complete. The last item is always the final reply.
    Raises TooLong if the newest message leaves no room for a reply."""
    messages = fit(messages, max_new_tokens, context=context)
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids(messages)], device=device)
    tokens = stream(model, ids, max_new_tokens, temperature, top_p=top_p if temperature > 0 else None,
                    eos_token_id=IM_END_ID, generator=generator)  # stream itself runs without gradients
    new = []
    while True:
        # bf16 on a GPU, as in training. Entered per token, so it never stays on while this
        # generator waits between yields.
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            token = next(tokens, None)
        if token is None:
            break
        new.append(token)
        text = decode(new)
        if not text.endswith("\ufffd"):  # the end of a character is still to come
            yield text
    yield decode(new).rstrip("\ufffd")  # cut off mid-character: show what's complete
