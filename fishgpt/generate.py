"""Text generation with caches: the prompt is read once, then one token at a time."""

from __future__ import annotations

import torch

from .cache import FishCache
from .model import FishGPT


@torch.no_grad()
def generate(
    model: FishGPT,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Continue each prompt in the batch. temperature 0 means always take the top token.

    Every prompt in a batch must be the same length (there is no padding support yet).
    Returns the prompt followed by the new tokens.
    """
    cache = FishCache(model.config.num_layers)
    logits = model(input_ids, cache=cache).logits[:, -1]
    tokens = [input_ids]
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    for _ in range(max_new_tokens):
        next_token = _pick(logits.float(), temperature, top_k, generator)
        if eos_token_id is not None:
            next_token = torch.where(finished, torch.full_like(next_token, eos_token_id), next_token)
            finished |= next_token == eos_token_id
        tokens.append(next_token[:, None])
        if eos_token_id is not None and finished.all():
            break
        logits = model(next_token[:, None], cache=cache).logits[:, -1]
    return torch.cat(tokens, dim=1)


def _pick(logits, temperature, top_k, generator):
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None:
        cutoff = logits.topk(top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
    return torch.multinomial(logits.softmax(dim=-1), 1, generator=generator)[:, 0]
