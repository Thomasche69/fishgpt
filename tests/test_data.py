"""Checks for the training-data pipeline (docs/superpowers/specs/2026-11-30-fishgpt-data-design.md).

Everything runs on tiny fake inputs in a temporary folder; the `slow` tests read small pieces of
the real datasets over the network.
"""

from types import SimpleNamespace

import pytest

from fishgpt.config import fish_m, fish_s, qwen35_08b
from fishgpt.data.hub import HubError, HubStore, LocalStore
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


# ---- storage ------------------------------------------------------------------------------


def test_local_store(tmp_path):
    store, f = LocalStore(tmp_path / "repo"), tmp_path / "a.bin"
    f.write_bytes(b"abc")
    assert not store.exists("x/a.bin") and store.size("x/a.bin") is None
    store.upload(f, "x/a.bin")
    assert store.exists("x/a.bin") and store.size("x/a.bin") == 3
    got = store.download("x/a.bin", tmp_path / "dl")
    assert got == tmp_path / "dl" / "x" / "a.bin" and got.read_bytes() == b"abc"
    store.delete_folder("x")
    assert not store.exists("x/a.bin")


class FakeHTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"{status} error; headers: Authorization: Bearer hf_SECRET123")
        self.response = SimpleNamespace(status_code=status)


class FailingApi:
    """Stands in for HfApi: every call fails with an error that quotes the token."""

    def __init__(self, status):
        self.status = status

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise FakeHTTPError(self.status)

        return fail


@pytest.mark.parametrize("status, words", [(401, "doesn't accept"), (403, "can't write"), (404, "not found")])
def test_hub_errors_explain_and_hide_the_token(tmp_path, status, words):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    store = HubStore("someone/fishgpt-data", token="hf_SECRET123", api=FailingApi(status))
    with pytest.raises(HubError) as e:
        store.upload(f, "x/a.bin")
    assert words in str(e.value) and "hf_SECRET123" not in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__


def test_hub_store_needs_a_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(HubError, match="HF_TOKEN is not set"):
        HubStore("someone/fishgpt-data")
