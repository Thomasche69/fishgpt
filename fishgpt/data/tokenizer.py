"""SmolLM's tokenizer (identical in SmolLM and SmolLM2), pinned to one revision.

All text is encoded as plain text: a web page that happens to contain the string
"<|endoftext|>" must not turn into a document break. Only the separators and chat markers the
data pipeline adds itself become the special IDs below.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

TOKENIZER_REPO = "HuggingFaceTB/SmolLM2-135M"
TOKENIZER_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
VOCAB_SIZE = 49152
EOS_ID, IM_START_ID, IM_END_ID = 0, 1, 2


@lru_cache(maxsize=1)
def _tokenizer_file() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=TOKENIZER_REVISION))


@lru_cache(maxsize=1)
def load_tokenizer() -> Tokenizer:
    tok = Tokenizer.from_file(str(_tokenizer_file()))
    tok.encode_special_tokens = True  # special-token strings inside text stay ordinary text
    problems = []
    if tok.get_vocab_size() != VOCAB_SIZE:
        problems.append(f"{tok.get_vocab_size()} entries, expected {VOCAB_SIZE}")
    for name, expected in [("<|endoftext|>", EOS_ID), ("<|im_start|>", IM_START_ID), ("<|im_end|>", IM_END_ID)]:
        if tok.token_to_id(name) != expected:
            problems.append(f"{name} is {tok.token_to_id(name)}, expected {expected}")
    if problems:
        raise ValueError("Unexpected tokenizer: " + "; ".join(problems))
    return tok


@lru_cache(maxsize=1)
def tokenizer_info() -> dict:
    """What every manifest records, so data made with another tokenizer is caught."""
    sha = hashlib.sha256(_tokenizer_file().read_bytes()).hexdigest()
    return {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REVISION, "sha256": sha}


def encode(texts: list[str]) -> list[list[int]]:
    return [e.ids for e in load_tokenizer().encode_batch(texts, add_special_tokens=False)]


def decode(ids: list[int]) -> str:
    return load_tokenizer().decode(list(ids), skip_special_tokens=False)
