"""Text generation with caches: the prompt is read once, then one token at a time."""

from __future__ import annotations

from collections.abc import Iterator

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
    top_p: float | None = None,
    eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Continue each prompt in the batch. temperature 0 means always take the top token.

    When sampling, the scores are divided by the temperature, then cut to the top_k most
    likely tokens, then to the top_p set (see top_p_filter), in the same order as Hugging Face.
    Every prompt in a batch must be the same length (there is no padding support yet).
    Returns the prompt followed by the new tokens.
    """
    _check_top_p(top_p)
    cache = FishCache(model.config.num_layers)
    logits = model(input_ids, cache=cache).logits[:, -1]
    tokens = [input_ids]
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    for _ in range(max_new_tokens):
        next_token = _pick(logits.float(), temperature, top_k, top_p, generator)
        if eos_token_id is not None:
            next_token = torch.where(finished, torch.full_like(next_token, eos_token_id), next_token)
            finished |= next_token == eos_token_id
        tokens.append(next_token[:, None])
        if eos_token_id is not None and finished.all():
            break
        logits = model(next_token[:, None], cache=cache).logits[:, -1]
    return torch.cat(tokens, dim=1)


@torch.no_grad()
def stream(
    model: FishGPT,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
) -> Iterator[int]:
    """Like generate, for one prompt ([1, n]), but hands over each new token as soon as it is
    picked, so a chat can show the reply as it grows. Stops at eos_token_id (not handed over)
    or after max_new_tokens."""
    if input_ids.shape[0] != 1:
        raise ValueError(f"stream takes one prompt, got a batch of {input_ids.shape[0]}")
    _check_top_p(top_p)
    cache = FishCache(model.config.num_layers)
    logits = model(input_ids, cache=cache).logits[:, -1]
    for i in range(max_new_tokens):
        token = _pick(logits.float(), temperature, top_k, top_p, generator)
        if token.item() == eos_token_id:
            return
        yield token.item()
        if i + 1 < max_new_tokens:
            logits = model(token[:, None], cache=cache).logits[:, -1]


def _check_top_p(top_p):
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError(f"top_p must be above 0 and at most 1, got {top_p}")


def _pick(logits, temperature, top_k, top_p, generator):
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None:
        cutoff = logits.topk(top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    return torch.multinomial(logits.softmax(dim=-1), 1, generator=generator)[:, 0]


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep the smallest set of most likely tokens whose probabilities add up to at least top_p.

    A confident model may keep 2 tokens, an unsure one 200; top_k always keeps k. A token
    stays while the tokens more likely than it add up to less than top_p, so the most likely
    token always stays. Every other score becomes -inf.
    """
    if top_p >= 1:
        return logits  # keep everything (and avoid rounding dropping the rarest tokens)
    probs, order = logits.softmax(dim=-1).sort(dim=-1, descending=True)
    more_likely = probs.cumsum(dim=-1) - probs  # total probability of the tokens ranked above
    drop = more_likely >= top_p
    drop[..., 0] = False
    return logits.masked_fill(drop.scatter(-1, order, drop), float("-inf"))
