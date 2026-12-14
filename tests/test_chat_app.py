"""chat.py: the browser page for talking to a trained fishgpt."""

from dataclasses import asdict

import pytest
import torch

gr = pytest.importorskip("gradio")

from chat import NOTICE, build_app, describe, history_messages, main, make_respond  # noqa: E402
from fishgpt.config import FishConfig  # noqa: E402
from fishgpt.model import FishGPT  # noqa: E402
from test_chatbot import TINY  # noqa: E402


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    return FishGPT(FishConfig(**TINY, mtp_num_layers=0)).eval()


def save(model, path, stage):
    torch.save({"model": model.state_dict(), "model_config": asdict(model.config),
                "train_config": {"stage": stage}, "step": 1234, "eval_loss": 1.75}, path)
    return path


@pytest.fixture
def saved_chat_model(tiny_model, tmp_path):
    return save(tiny_model, tmp_path / "final.pt", "chat")


@pytest.fixture
def saved_pretrain_model(tiny_model, tmp_path):
    return save(tiny_model, tmp_path / "final.pt", "pretrain")


@pytest.fixture
def launches(monkeypatch):
    calls = []
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **kwargs: calls.append(kwargs))
    return calls


def test_history_messages_reads_every_content_shape():
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
               {"role": "assistant", "content": None}]
    assert history_messages(history) == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]


def test_respond_answers_with_growing_text(tiny_model):
    texts = list(make_respond(tiny_model)("Hi", [], "", 0.0, 0.9, 5))
    assert texts and all(later.startswith(earlier) for earlier, later in zip(texts, texts[1:]))


def test_respond_uses_the_system_prompt_only_when_there_is_one(tiny_model, monkeypatch):
    seen = []
    monkeypatch.setattr("chat.reply", lambda model, messages, **kw: iter([seen.append(messages) or "ok"]))
    respond = make_respond(tiny_model)
    list(respond("Hi", [{"role": "user", "content": "Yo"}, {"role": "assistant", "content": "Hey"}], "  ", 0.7, 0.9, 64))
    list(respond("Hi", [], "Be brief.", 0.7, 0.9, 64))
    assert seen[0] == [{"role": "user", "content": "Yo"}, {"role": "assistant", "content": "Hey"},
                       {"role": "user", "content": "Hi"}]
    assert seen[1] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]


def test_a_message_too_long_is_answered_not_crashed(tiny_model):
    texts = list(make_respond(tiny_model)("word " * 3000, [], "", 0.7, 0.9, 256))
    assert "too long" in texts[-1]


def test_a_missing_file_says_where_to_put_it(tmp_path, capsys):
    assert main([str(tmp_path / "nope.pt")]) == 2
    assert "runs/chat-fish_s/final.pt" in capsys.readouterr().out


def test_launch_is_local_only(saved_chat_model, launches):
    assert main([str(saved_chat_model), "--device", "cpu"]) == 0
    (kwargs,) = launches
    assert kwargs["server_name"] == "127.0.0.1" and kwargs["share"] is False and kwargs["server_port"] is None


def test_a_given_port_is_used(saved_chat_model, launches):
    assert main([str(saved_chat_model), "--device", "cpu", "--port", "7999"]) == 0
    assert launches[0]["server_port"] == 7999


def test_a_pretrained_file_gets_a_warning(saved_pretrain_model, launches, capsys):
    assert main([str(saved_pretrain_model), "--device", "cpu"]) == 0
    assert "pretrain" in capsys.readouterr().out and launches


def test_the_page_says_what_model_it_is(tiny_model):
    chat_page = build_app(tiny_model, {"stage": "chat", "step": 1234, "eval_loss": 1.75})
    assert "1,234" in chat_page.description and "1.75" in chat_page.description
    assert "pretrain" not in chat_page.description
    pretrain_page = build_app(tiny_model, {"stage": "pretrain", "step": 8445, "eval_loss": 2.746})
    assert "pretrain" in pretrain_page.description


def test_the_page_shows_active_parameters_for_an_moe_model(tiny_model):
    torch.manual_seed(0)
    moe = FishGPT(FishConfig(**TINY, mtp_num_layers=0, num_experts=8, num_experts_per_tok=2,
                             moe_intermediate_size=16, shared_expert_intermediate_size=16)).eval()
    info = {"stage": "chat", "step": 1234, "eval_loss": 1.75}
    total, active = sum(p.numel() for p in moe.parameters()), moe.num_active_params(include_mtp=True)
    assert active < total
    assert describe(moe, info).startswith(f"{total / 1e6:.1f}M parameters, {active / 1e6:.1f}M active per token · chat stage")
    dense = describe(tiny_model, info)
    assert "active per token" not in dense
    assert dense.startswith(f"{sum(p.numel() for p in tiny_model.parameters()) / 1e6:.1f}M parameters · chat stage")


def test_a_file_that_isnt_the_model_is_reported_not_crashed(tmp_path, capsys):
    broken = tmp_path / "final.pt"
    broken.write_bytes(b"bplist00 just some dragged text")  # what a text clipping or a cut-off download gives
    assert main([str(broken), "--device", "cpu"]) == 1
    assert "couldn't read" in capsys.readouterr().out


# --- From the final review: what the model sees must stay a clean, alternating chat ---------

def recording(monkeypatch, answer="ok"):
    seen = []
    monkeypatch.setattr("chat.reply", lambda model, messages, **kw: iter([seen.append(messages) or answer]))
    return seen


def test_an_unexpected_error_is_answered_not_crashed(tiny_model, monkeypatch, capsys):
    def broken(*args, **kwargs):
        raise RuntimeError("something odd")
        yield
    monkeypatch.setattr("chat.reply", broken)
    texts = list(make_respond(tiny_model)("Hi", [], "", 0.7, 0.9, 64))
    assert texts[-1].startswith(NOTICE) and "terminal" in texts[-1]
    assert "something odd" in capsys.readouterr().err  # the details go to the terminal


def test_main_stops_cleanly_when_the_tokenizer_cant_load(saved_chat_model, launches, monkeypatch, capsys):
    def offline(texts):
        raise OSError("no internet")
    monkeypatch.setattr("chat.encode", offline)
    assert main([str(saved_chat_model), "--device", "cpu"]) == 1 and not launches
    assert "tokenizer" in capsys.readouterr().out


def test_history_keeps_only_whole_turns():
    history = [{"role": "user", "content": ""}, {"role": "assistant", "content": "answer to nothing"},
               {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
               {"role": "user", "content": "Yo"}, {"role": "assistant", "content": " "},
               {"role": "user", "content": "word " * 3000}, {"role": "assistant", "content": NOTICE + "too long"}]
    assert history_messages(history) == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]


def test_an_empty_message_isnt_sent_to_the_model(tiny_model, monkeypatch):
    seen = recording(monkeypatch)
    texts = list(make_respond(tiny_model)("   ", [], "", 0.7, 0.9, 64))
    assert not seen and texts[-1].startswith(NOTICE)


def test_a_refused_message_is_left_out_of_later_turns(tiny_model, monkeypatch):
    respond = make_respond(tiny_model)
    big = "word " * 3000
    (notice,) = [t for t in respond(big, [], "", 0.7, 0.9, 256)][-1:]
    seen = recording(monkeypatch)
    history = [{"role": "user", "content": "My name is Ada."}, {"role": "assistant", "content": "Nice to meet you."},
               {"role": "user", "content": big}, {"role": "assistant", "content": notice}]
    list(respond("What is my name?", history, "", 0.7, 0.9, 256))
    assert seen[0] == [{"role": "user", "content": "My name is Ada."}, {"role": "assistant", "content": "Nice to meet you."},
                       {"role": "user", "content": "What is my name?"}]
