"""The chat core: loading final.pt, building prompts as training did, fitting the window, streaming."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fishgpt.chatbot import CONTEXT, TooLong, fit, load, prompt_ids, reply
from fishgpt.config import FishConfig
from fishgpt.data.chat import render
from fishgpt.data.tokenizer import IM_END_ID, VOCAB_SIZE, decode, encode
from fishgpt.generate import generate, stream
from fishgpt.model import FishGPT

TINY = dict(vocab_size=49152, hidden_size=32, num_layers=4, intermediate_size=64, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=16, linear_value_head_dim=16, chunk_size=8)

CONVO = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi!"},
         {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "What is 2+2?"}]


def test_prompt_matches_the_training_format():
    full = render(CONVO + [{"role": "assistant", "content": "Four."}]).ids.tolist()
    ids = prompt_ids(CONVO)
    assert full[:len(ids)] == ids and ids[-1] != IM_END_ID


def test_fit_drops_the_oldest_turns_and_keeps_the_system_prompt():
    system = {"role": "system", "content": "Be brief."}
    turns = [{"role": r, "content": f"{r} {i} " + "word " * 40} for i in range(6) for r in ("user", "assistant")]
    kept = fit([system, *turns, {"role": "user", "content": "last"}], max_new_tokens=50, context=300)
    assert kept[0] == system and kept[-1]["content"] == "last" and kept[1]["role"] == "user"
    assert len(prompt_ids(kept)) + 50 <= 300 and len(kept) < 14


def test_fit_leaves_a_short_chat_alone():
    assert fit(CONVO, 256) == CONVO


def test_fit_refuses_a_message_too_long_for_the_window():
    with pytest.raises(TooLong, match="too long"):
        fit([{"role": "user", "content": "word " * 3000}], max_new_tokens=256)
    assert CONTEXT == 2048


def test_load_gives_back_the_saved_model(tmp_path):
    model = FishGPT(FishConfig(**TINY, mtp_num_layers=0))
    torch.save({"model": model.state_dict(), "model_config": asdict(model.config),
                "train_config": {"stage": "chat"}, "step": 7, "eval_loss": 1.5}, tmp_path / "final.pt")
    loaded, info = load(tmp_path / "final.pt")
    assert not loaded.training and info == {"stage": "chat", "step": 7, "eval_loss": 1.5}
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), loaded.state_dict().values()))


class Scripted(nn.Module):
    """A stand-in model whose next token is always the next one in `script`."""

    def __init__(self, script: list[int]):
        super().__init__()
        self.script, self.calls = script, 0
        self.config = SimpleNamespace(num_layers=1)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, cache=None):
        logits = torch.zeros(1, input_ids.shape[1], VOCAB_SIZE)
        logits[0, -1, self.script[min(self.calls, len(self.script) - 1)]] = 100.0
        self.calls += 1
        return SimpleNamespace(logits=logits)


HI = [{"role": "user", "content": "Hi"}]


def test_greedy_streaming_gives_what_generate_gives():
    torch.manual_seed(0)
    model = FishGPT(FishConfig(**TINY, mtp_num_layers=0)).eval()
    ids = torch.tensor([prompt_ids(HI)])
    want = generate(model, ids, 12)[0, ids.shape[1]:].tolist()
    assert list(stream(model, ids, 12)) == want


def test_reply_stops_at_the_end_of_the_turn():
    a, b = encode(["Hello", " there"])
    texts = list(reply(Scripted([*a, *b, IM_END_ID, *a]), HI, temperature=0))
    assert texts[-1] == "Hello there"
    assert all(later.startswith(earlier) for earlier, later in zip(texts, texts[1:]))


def test_reply_never_shows_half_a_character():
    script = encode(["\U0001F41F fish \u65e5\u672c"])[0]
    assert any("\ufffd" in decode(script[:i]) for i in range(1, len(script)))  # the test means something
    texts = list(reply(Scripted([*script, IM_END_ID]), HI, temperature=0))
    assert texts[-1] == "\U0001F41F fish \u65e5\u672c" and not any("\ufffd" in t for t in texts)


def test_reply_stops_at_the_longest_reply():
    script = encode(["one two three four five"])[0]
    texts = list(reply(Scripted(script), HI, temperature=0, max_new_tokens=3))
    assert texts[-1] == decode(script[:3])


def test_reply_always_ends_with_the_final_text_even_when_empty():
    assert list(reply(Scripted([IM_END_ID]), HI, temperature=0)) == [""]
