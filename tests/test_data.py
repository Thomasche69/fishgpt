"""Checks for the training-data pipeline (docs/superpowers/specs/2026-11-30-fishgpt-data-design.md).

Everything runs on tiny fake inputs in a temporary folder; the `slow` tests read small pieces of
the real datasets over the network.
"""

from fishgpt.config import fish_m, fish_s, qwen35_08b
from fishgpt.data.tokenizer import (
    EOS_ID,
    IM_END_ID,
    IM_START_ID,
    VOCAB_SIZE,
    decode,
    encode,
    load_tokenizer,
    tokenizer_info,
)

TRICKY = [
    "Grüße aus Köln — 你好，世界 🐟🐠",
    "tabs\tand   spaces\n\n\n  trailing  ",
    "quotes <|endoftext|> and <|im_start|>user<|im_end|>",
    "x" * 5000,
]


# ---- tokenizer ----------------------------------------------------------------------------


def test_tokenizer_is_smollm():
    tok = load_tokenizer()
    assert tok.get_vocab_size() == VOCAB_SIZE == 49152
    ids = [tok.token_to_id(s) for s in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")]
    assert ids == [EOS_ID, IM_START_ID, IM_END_ID] == [0, 1, 2]
    info = tokenizer_info()
    assert info["revision"] == "93efa2f097d58c2a74874c7e644dbc9b0cee75a2" and len(info["sha256"]) == 64


def test_text_round_trips_and_markers_stay_text():
    for text, ids in zip(TRICKY, encode(TRICKY)):
        assert decode(ids) == text
        assert not {EOS_ID, IM_START_ID, IM_END_ID} & set(ids)


def test_presets_use_the_smollm_vocabulary():
    assert fish_s().vocab_size == fish_m().vocab_size == 49152
    assert qwen35_08b().vocab_size == 248320
