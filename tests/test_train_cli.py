"""train.py end to end, on the fake dataset the data tests build (real tokenizer, made-up text)."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from fishgpt.config import FishConfig
from fishgpt.data.chat import render
from fishgpt.data.hub import LocalStore
from fishgpt.train.loop import TrainConfig
from test_data import fake_dataset  # noqa: F401  (a pytest fixture)
from train import main, prompt_ids

TINY = dict(vocab_size=49152, hidden_size=32, num_layers=4, intermediate_size=64, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=16, linear_value_head_dim=16, chunk_size=8)
SMALL_RUN = ["--seq-len", "32", "--micro-batch", "2", "--batch-tokens", "128", "--warmup-steps", "1",
             "--eval-every", "5", "--eval-batches", "2", "--log-every", "5", "--device", "cpu"]


def entries(out):
    return [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]


def test_pretrain_then_chat(tmp_path, fake_dataset, capsys):  # noqa: F811
    out, work = tmp_path / "pre", tmp_path / "work"
    args = ["pretrain", "--out", str(out), "--epochs", "1", *SMALL_RUN]
    assert main([*args, "--stop-at-step", "3"], store=fake_dataset, work=work, model_config=FishConfig(**TINY)) == 0
    assert "paused at step 3" in capsys.readouterr().out
    assert main(args, store=fake_dataset, work=work, model_config=FishConfig(**TINY)) == 0
    printed = capsys.readouterr().out
    assert "resumed at step 3" in printed and "done:" in printed
    assert "The capital of France is" in printed  # sample continuations were shown at each evaluation
    final = torch.load(out / "final.pt", weights_only=True)
    assert any("eval_loss" in e for e in entries(out))

    chat = tmp_path / "chat"
    args = ["chat", "--out", str(chat), "--init-from", str(out / "final.pt"), "--epochs", "6", *SMALL_RUN]
    assert main([*args, "--stop-at-step", "0"], store=fake_dataset, work=work, model_config=FishConfig(**TINY)) == 0
    at_start = torch.load(chat / "checkpoints" / "ckpt-0000000.pt", weights_only=True)["model"]
    assert all(torch.equal(at_start[k], v) for k, v in final["model"].items())  # began from the pretrained weights
    assert main(args, store=fake_dataset, work=work, model_config=FishConfig(**TINY)) == 0
    assert "What is the capital of France? -> " in capsys.readouterr().out
    trained = torch.load(chat / "final.pt", weights_only=True)["model"]
    assert not torch.equal(trained["embed_tokens.weight"], final["model"]["embed_tokens.weight"])


def test_a_mirror_lets_another_machine_resume(tmp_path, fake_dataset):  # noqa: F811
    mirror = LocalStore(tmp_path / "runs-repo")
    args = ["pretrain", "--epochs", "1", "--no-samples", *SMALL_RUN]
    first = ["--out", str(tmp_path / "machine-1"), "--stop-at-step", "4"]
    assert main([*args, *first], store=fake_dataset, work=tmp_path / "w1", model_config=FishConfig(**TINY),
                mirror=mirror) == 0
    second = ["--out", str(tmp_path / "machine-2")]
    assert main([*args, *second], store=fake_dataset, work=tmp_path / "w2", model_config=FishConfig(**TINY),
                mirror=mirror) == 0
    log = (tmp_path / "machine-2" / "train.log").read_text()
    assert "resumed at step 4" in log
    assert {"runs/pretrain-custom/final.pt", "runs/pretrain-custom/loss.png"} <= set(mirror.list_files("runs/pretrain-custom"))
    assert any(e["step"] == 0 for e in entries(tmp_path / "machine-2"))  # machine 1's history came along


class CountingStore(LocalStore):
    def __init__(self, root):
        super().__init__(root)
        self.downloaded = []

    def download(self, path, dest):
        self.downloaded.append(path)
        return super().download(path, dest)


def test_pretraining_downloads_all_its_data_before_the_first_step(tmp_path, fake_dataset):  # noqa: F811
    store = CountingStore(fake_dataset.root)  # mid-run downloads would stall the GPU, or fail
    args = ["pretrain", "--out", str(tmp_path / "pre"), "--epochs", "1", "--no-samples", *SMALL_RUN, "--stop-at-step", "1"]
    assert main(args, store=store, work=tmp_path / "w", model_config=FishConfig(**TINY)) == 0
    assert len({f for f in store.downloaded if f.startswith("pretrain/train/")}) == 6  # all six, after one step


class DownStore(LocalStore):
    def upload(self, local, path):
        raise OSError("the Hub is down")


def test_a_run_whose_last_upload_fails_does_not_say_done(tmp_path, fake_dataset, capsys):  # noqa: F811
    args = ["pretrain", "--out", str(tmp_path / "pre"), "--epochs", "1", "--no-samples", *SMALL_RUN]
    code = main(args, store=fake_dataset, work=tmp_path / "w", model_config=FishConfig(**TINY),
                mirror=DownStore(tmp_path / "hub"))
    printed = capsys.readouterr().out
    assert code == 1 and "isn't on the mirror" in printed and "done:" not in printed


def test_init_from_a_different_shape_is_refused(tmp_path, fake_dataset, capsys):  # noqa: F811
    other = tmp_path / "other.pt"
    torch.save({"model": {}, "model_config": {"hidden_size": 64}, "step": 1}, other)
    code = main(["chat", "--out", str(tmp_path / "chat"), "--init-from", str(other), *SMALL_RUN],
                store=fake_dataset, work=tmp_path / "w", model_config=FishConfig(**TINY))
    assert code == 1 and "hidden_size 64 there, 32 here" in capsys.readouterr().out


def test_chat_prompts_match_the_training_format():
    rendered = render([{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello!"}])
    reply_starts = int(np.flatnonzero(rendered.mask)[0])
    assert prompt_ids("chat", "Hi there") == rendered.ids[:reply_starts].tolist()


def test_missing_settings_are_explained(monkeypatch, capsys):
    monkeypatch.delenv("FISHGPT_DATA_REPO", raising=False)
    assert main(["pretrain"]) == 2
    assert "FISHGPT_DATA_REPO" in capsys.readouterr().out


def test_init_from_accepts_a_file_saved_before_the_moe_settings(tmp_path, fake_dataset, capsys):  # noqa: F811
    from fishgpt.model import FishGPT
    config = FishConfig(**TINY)
    old = {k: v for k, v in asdict(config).items()
           if k not in ("num_experts", "num_experts_per_tok", "moe_intermediate_size",
                        "shared_expert_intermediate_size", "router_aux_loss_coef")}
    path = tmp_path / "final.pt"
    torch.save({"model": FishGPT(config).state_dict(), "model_config": old, "step": 1}, path)
    main(["chat", "--out", str(tmp_path / "chat"), "--init-from", str(path), *SMALL_RUN],
         store=fake_dataset, work=tmp_path / "w", model_config=config)
    printed = capsys.readouterr().out
    assert "initial weights from" in printed and "holds a different model" not in printed


MOE = dict(TINY, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16)


def test_tokens_sets_the_number_of_steps(tmp_path, fake_dataset):  # noqa: F811
    out = tmp_path / "pre"
    args = ["pretrain", "--out", str(out), "--tokens", "640", "--no-samples", *SMALL_RUN]
    assert main(args, store=fake_dataset, work=tmp_path / "w", model_config=FishConfig(**TINY)) == 0
    assert [e["step"] for e in entries(out) if "loss" in e][-1] == 5


def test_tokens_below_one_step_is_refused(tmp_path, fake_dataset, capsys):  # noqa: F811
    with pytest.raises(ValueError, match="tokens"):
        TrainConfig(tokens=64, seq_len=32, micro_batch=2, batch_tokens=128)
    args = ["pretrain", "--out", str(tmp_path / "pre"), "--tokens", "64", "--no-samples", *SMALL_RUN]
    assert main(args, store=fake_dataset, work=tmp_path / "w", model_config=FishConfig(**TINY)) == 2
    assert "tokens" in capsys.readouterr().out


def moe_run(tmp_path, fake_dataset, out, *extra):  # noqa: F811
    args = ["pretrain", "--out", str(out), "--tokens", "640", "--no-samples", *SMALL_RUN, *extra]
    return main(args, store=fake_dataset, work=tmp_path / "w", model_config=FishConfig(**MOE))


def test_an_moe_run_logs_balance_and_expert_use(tmp_path, fake_dataset):  # noqa: F811
    out = tmp_path / "moe"
    assert moe_run(tmp_path, fake_dataset, out, "--log-every", "1") == 0
    trains = [e for e in entries(out) if "loss" in e]
    assert len(trains) == 5
    for e in trains:
        assert e["balance_loss"] > 0 and e["expert_min_share"] <= 1 <= e["expert_max_share"]
        assert "memory_gb" not in e  # CPU


def test_a_dense_run_logs_no_moe_fields(tmp_path, fake_dataset):  # noqa: F811
    out = tmp_path / "dense"
    args = ["pretrain", "--out", str(out), "--tokens", "640", "--no-samples", *SMALL_RUN, "--log-every", "1"]
    assert main(args, store=fake_dataset, work=tmp_path / "w", model_config=FishConfig(**TINY)) == 0
    trains = [e for e in entries(out) if "loss" in e]
    assert trains and not any({"balance_loss", "expert_min_share", "expert_max_share"} & set(e) for e in trains)


def test_an_moe_run_resumes_exactly(tmp_path, fake_dataset):  # noqa: F811
    assert moe_run(tmp_path, fake_dataset, tmp_path / "a") == 0
    assert moe_run(tmp_path, fake_dataset, tmp_path / "b", "--stop-at-step", "2") == 0
    assert moe_run(tmp_path, fake_dataset, tmp_path / "b") == 0
    a, b = (torch.load(d / "final.pt")["model"] for d in (tmp_path / "a", tmp_path / "b"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_a_tokens_run_ends_with_an_eval_at_exactly_those_tokens(tmp_path, fake_dataset):  # noqa: F811
    """The pilot's verdict compares each run's last eval entry with the --tokens it was given."""
    out = tmp_path / "pre"
    args = ["pretrain", "--out", str(out), "--tokens", "640", "--no-samples", *SMALL_RUN, "--eval-every", "100"]
    assert main([*args, "--stop-at-step", "3"], store=fake_dataset, work=tmp_path / "w",
                model_config=FishConfig(**TINY)) == 0
    assert main(args, store=fake_dataset, work=tmp_path / "w", model_config=FishConfig(**TINY)) == 0
    last = [e for e in entries(out) if "eval_loss" in e][-1]
    assert (last["step"], last["tokens"]) == (5, 640)


def test_an_moe_model_refuses_mtp(tmp_path, fake_dataset, capsys, monkeypatch):  # noqa: F811
    """MTP stays off for MoE (a non-goal of the MoE design): --mtp-weight would quietly build a
    64-expert MTP layer that no balancing loss covers. Refused before anything is built or written."""
    import train

    def built(*args, **kwargs):
        raise AssertionError("the model was built")

    monkeypatch.setattr(train, "FishGPT", built)
    for model, config in ((["--model", "fish_s_moe"], None), ([], FishConfig(**MOE))):
        out = tmp_path / "run"
        args = ["pretrain", "--out", str(out), "--tokens", "640", "--mtp-weight", "0.3", "--no-samples", *SMALL_RUN, *model]
        assert main(args, store=fake_dataset, work=tmp_path / "w", model_config=config) == 2
        printed = capsys.readouterr().out
        assert printed.startswith("Stopped:") and "--mtp-weight" in printed
        assert not out.exists()

    monkeypatch.undo()  # a dense model still trains its MTP head
    args = ["pretrain", "--out", str(tmp_path / "dense"), "--tokens", "640", "--mtp-weight", "0.3", "--no-samples",
            *SMALL_RUN, "--stop-at-step", "1"]
    assert main(args, store=fake_dataset, work=tmp_path / "w", model_config=FishConfig(**TINY)) == 0
