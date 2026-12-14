"""Checks for the training loop (fishgpt/train/loop.py), on a tiny model and made-up data."""

import json
import signal
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from fishgpt.config import FishConfig
from fishgpt.model import FishGPT
from fishgpt.train.checkpoint import Checkpoints
from fishgpt.train.loader import ChatStream, PretrainStream
from fishgpt.train.loop import TrainConfig, _check_same, accumulate_gradients, expert_shares, train, wants_compile

VOCAB = 97
SEQ = 16


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return FishGPT(FishConfig(
        vocab_size=VOCAB, hidden_size=64, num_layers=4, intermediate_size=96, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, chunk_size=8,
    ))


def shards(tmp_path, n=3, tokens=400, pattern=False):
    """Pretraining shards: random tokens, or a short repeating pattern a model can learn."""
    rng = np.random.default_rng(0)
    paths = []
    for i in range(n):
        data = np.tile(np.arange(1, 9), tokens // 8) if pattern else rng.integers(1, VOCAB, tokens)
        path = tmp_path / f"s{i}.bin"
        data.astype("<u2").tofile(path)
        paths.append(path)
    return paths, [tokens] * n


def config(**overrides):
    settings = dict(seq_len=SEQ, micro_batch=2, batch_tokens=2 * 2 * SEQ, epochs=0.5, lr=0.01, warmup_steps=1,
                    decay_fraction=0.5, eval_every=4, eval_batches=2, log_every=1, save_every_minutes=60.0)
    settings.update(overrides)
    return TrainConfig(**settings)


def run(tmp_path, out, cfg, model_seed=0, pattern=False, model=None):
    """One training session, as a fresh process would start it: new model, new stream."""
    paths, sizes = shards(tmp_path, pattern=pattern)
    stream = PretrainStream(sizes, lambda i: paths[i], cfg.seq_len, cfg.micro_batch)
    evals = PretrainStream(sizes[:1], lambda i: paths[i], cfg.seq_len, cfg.micro_batch)
    eval_batches = [evals.next_batch() for _ in range(cfg.eval_batches)]
    model = model or tiny_model(model_seed)
    result = train(cfg, model, stream, eval_batches, Checkpoints(out, log=lambda m: None), out,
                   torch.device("cpu"), log=lambda m: None)
    return result, model


def test_stopping_and_resuming_gives_exactly_the_same_model(tmp_path):
    cfg = config()  # 0.5 epoch of 3 x 400 tokens in steps of 64: 9 steps
    done, straight = run(tmp_path, tmp_path / "a", cfg)
    assert done["status"] == "done" and done["step"] == 9
    paused, _ = run(tmp_path, tmp_path / "b", replace(cfg, stop_at_step=4))
    assert paused["status"] == "paused" and paused["step"] == 4
    resumed, model = run(tmp_path, tmp_path / "b", cfg, model_seed=123)  # its own start is thrown away
    assert resumed["status"] == "done" and resumed["step"] == 9
    for (name, a), (_, b) in zip(straight.state_dict().items(), model.state_dict().items()):
        assert torch.equal(a, b), name
    losses = lambda out: [e["loss"] for e in map(json.loads, (out / "metrics.jsonl").read_text().splitlines()) if "loss" in e]
    assert losses(tmp_path / "a") == losses(tmp_path / "b")


def test_resuming_with_different_settings_is_refused(tmp_path):
    cfg = config()
    run(tmp_path, tmp_path / "a", replace(cfg, stop_at_step=2))
    with pytest.raises(ValueError, match="lr"):
        run(tmp_path, tmp_path / "a", replace(cfg, lr=0.02))
    run(tmp_path, tmp_path / "a", replace(cfg, eval_every=2, log_every=3))  # settings that don't change the result may


def test_a_time_budget_pauses_with_a_checkpoint(tmp_path):
    result, _ = run(tmp_path, tmp_path / "a", config(max_minutes=0.0))
    assert result["status"] == "paused" and result["step"] == 0
    assert list((tmp_path / "a").glob("ckpt-*.pt"))


def test_training_learns_and_writes_its_results(tmp_path):
    result, _ = run(tmp_path, tmp_path / "a", config(epochs=2.0, lr=0.02), pattern=True)
    entries = [json.loads(line) for line in (tmp_path / "a" / "metrics.jsonl").read_text().splitlines()]
    evals = [e["eval_loss"] for e in entries if "eval_loss" in e]
    assert evals[-1] < 0.5 * evals[0]  # a repeating pattern is easy to learn
    final = torch.load(tmp_path / "a" / "final.pt", weights_only=True)
    assert final["model_config"]["vocab_size"] == VOCAB and final["step"] == result["step"]
    assert set(final["model"]) == set(tiny_model().state_dict())
    assert (tmp_path / "a" / "loss.png").read_bytes().startswith(b"\x89PNG")  # the loss chart, kept up to date


def test_a_chart_that_cant_be_drawn_doesnt_stop_training(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no fonts")

    monkeypatch.setattr("fishgpt.train.loop.plot_run", broken)
    result, _ = run(tmp_path, tmp_path / "a", config())
    assert result["status"] == "done"


def chat_batches():
    rng = np.random.default_rng(0)
    lengths = rng.integers(3, 14, 40)
    tokens = rng.integers(1, VOCAB, lengths.sum()).astype("<u2")
    mask = (rng.random(lengths.sum()) > 0.4).astype(np.uint8)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    stream = ChatStream(tokens, mask, offsets, seq_len=SEQ, rows=2)
    return [stream.next_batch() for _ in range(2)]


@pytest.mark.parametrize("masked", [False, True])
def test_accumulating_micro_batches_gives_the_gradient_of_one_big_batch(masked):
    batches = chat_batches()
    if not masked:
        batches = [(ids, None) for ids, _ in batches]
    big = (torch.cat([b[0] for b in batches]), None if not masked else torch.cat([b[1] for b in batches]))
    grads = []
    mtp_weight = 0.0 if masked else 0.3  # with a mask, the MTP part is weighted closely, not exactly
    for split in (batches, [big]):
        model = tiny_model().double()
        accumulate_gradients(model, split, mtp_weight=mtp_weight, device=torch.device("cpu"))
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert set(grads[0]) == set(grads[1])
    for name in grads[0]:
        torch.testing.assert_close(grads[0][name], grads[1][name], msg=name)


def test_the_chat_stage_trains_on_masked_batches(tmp_path):
    batches = chat_batches()

    class Repeat:  # an endless chat stream of the same two batches
        tokens_per_epoch = 4 * 2 * SEQ
        i = 0

        def next_batch(self):
            self.i += 1
            return batches[self.i % 2]

        def state_dict(self):
            return {"i": self.i}

        def load_state_dict(self, s):
            self.i = s["i"]

    cfg = config(stage="chat", epochs=1.0)
    result = train(cfg, tiny_model(), Repeat(), batches, Checkpoints(tmp_path / "c", log=lambda m: None),
                   tmp_path / "c", torch.device("cpu"), log=lambda m: None)
    assert result["status"] == "done" and np.isfinite(result["eval_loss"])


def interrupt_on_call(monkeypatch, owner, name, call):
    """Send this process a real Ctrl-C (SIGINT) right after owner.name has run `call` times."""
    original, calls = getattr(owner, name), [0]

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        calls[0] += 1
        if calls[0] == call:
            signal.raise_signal(signal.SIGINT)
        return result

    monkeypatch.setattr(owner, name, wrapped)


@pytest.mark.parametrize("when", ["before the update", "after the weights changed"])
def test_an_interrupt_saves_and_resumes_exactly(tmp_path, monkeypatch, when):
    cfg = config(epochs=1.0)
    _, straight = run(tmp_path, tmp_path / "straight", cfg)
    with monkeypatch.context() as m:
        if when == "before the update":
            interrupt_on_call(m, torch.nn.utils, "clip_grad_norm_", 3)
        else:  # AdamW steps second, so Muon and AdamW have both changed the weights
            interrupt_on_call(m, torch.optim.AdamW, "step", 3)
        first, _ = run(tmp_path, tmp_path / "stopped", cfg)
    assert first["status"] == "interrupted" and first["step"] in (2, 3)
    second, resumed = run(tmp_path, tmp_path / "stopped", cfg)
    assert second["status"] == "done"
    for (name, a), b in zip(straight.state_dict().items(), resumed.state_dict().values()):
        assert torch.equal(a, b), name


def test_a_non_finite_gradient_stops_before_the_weights_change(tmp_path):
    model = tiny_model()
    model.norm.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(FloatingPointError, match="gradient"):
        run(tmp_path, tmp_path / "out", config(), model=model)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_compiling_is_on_by_default_only_with_a_gpu():
    assert wants_compile(TrainConfig(), torch.device("cuda"))  # ~1.85x faster on an L4, and less memory
    assert not wants_compile(TrainConfig(), torch.device("cpu"))
    assert not wants_compile(TrainConfig(compile=False), torch.device("cuda"))
    assert wants_compile(TrainConfig(compile=True), torch.device("cpu"))


def test_resume_accepts_a_checkpoint_saved_before_the_moe_settings():
    cfg, model = config(), tiny_model()
    old = {k: v for k, v in asdict(model.config).items()
           if k not in ("num_experts", "num_experts_per_tok", "moe_intermediate_size",
                        "shared_expert_intermediate_size", "router_aux_loss_coef")}
    state = {"train_config": asdict(cfg), "model_config": old}
    _check_same(cfg, model, state)
    with pytest.raises(ValueError, match="size or shape"):
        _check_same(cfg, model, {**state, "model_config": {**old, "hidden_size": 128}})


def test_expert_shares():
    assert expert_shares(torch.tensor([[4, 4, 0, 8]])) == (0.0, 2.0)
    assert expert_shares(torch.zeros(2, 4, dtype=torch.long)) is None


def test_a_checkpoint_saved_before_tokens_existed_resumes():
    model = tiny_model()
    saved = {k: v for k, v in asdict(config()).items() if k != "tokens"}
    _check_same(config(), model, {"train_config": saved, "model_config": asdict(model.config)})  # raises nothing


def test_tokens_must_cover_a_step():
    with pytest.raises(ValueError, match="tokens"):
        config(tokens=config().batch_tokens - 1)


def test_dense_accumulation_returns_no_moe_parts():
    batches = [(ids, None) for ids, _ in chat_batches()]
    _, _, moe = accumulate_gradients(tiny_model(), batches, mtp_weight=0.0, device=torch.device("cpu"))
    assert moe == {}


def tiny_moe_model(seed=0):
    torch.manual_seed(seed)
    return FishGPT(FishConfig(
        vocab_size=VOCAB, hidden_size=64, num_layers=4, intermediate_size=96, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, chunk_size=8,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    ))


def test_moe_accumulation_returns_the_balance_and_summed_counts():
    batches = [(ids, None) for ids, _ in chat_batches()]
    model = tiny_moe_model()
    _, total, moe = accumulate_gradients(model, batches, mtp_weight=0.0, device=torch.device("cpu"))
    assert moe["balance"].ndim == 0 and moe["balance"] > 0
    assert moe["expert_counts"].shape == (4, 4)
    # every token is routed to 2 experts in every layer
    assert moe["expert_counts"].sum(1).tolist() == [total_tokens(batches) * 2] * 4


def total_tokens(batches):
    return sum(ids.numel() for ids, _ in batches)


def test_eval_entries_record_minutes(tmp_path):
    run(tmp_path, tmp_path / "a", config())
    entries = [json.loads(line) for line in (tmp_path / "a" / "metrics.jsonl").read_text().splitlines()]
    evals = [e for e in entries if "eval_loss" in e]
    assert evals and all(e["minutes"] >= 0 for e in evals)
    assert [e["minutes"] for e in evals] == sorted(e["minutes"] for e in evals)
    assert not any("memory_gb" in e for e in entries)  # peak GPU memory is logged on CUDA only


def test_the_start_line_counts_the_expert_parameters_for_moe_only(tmp_path):
    lines = []
    paths, sizes = shards(tmp_path)
    for name, model in (("dense", tiny_model()), ("moe", tiny_moe_model())):
        cfg = config(stop_at_step=0)
        stream = PretrainStream(sizes, lambda i: paths[i], cfg.seq_len, cfg.micro_batch)
        out = tmp_path / name
        train(cfg, model, stream, [stream.next_batch()], Checkpoints(out, log=lambda m: None), out,
              torch.device("cpu"), log=lines.append)
    starts = [line for line in lines if line.startswith("starting")]
    assert len(starts) == 2 and "BatchedMuon" not in starts[0] and "BatchedMuon" in starts[1]
