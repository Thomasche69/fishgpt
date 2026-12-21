"""Tests for Stage 4 preference data (pref.py), alignment losses/loader (align.py), and train.py align."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

from fishgpt.chatbot import load as load_chatbot, reply as chatbot_reply
from fishgpt.config import FishConfig
from fishgpt.data.chat import BadConversation
from fishgpt.data.hub import LocalStore
from fishgpt.data.pref import SMOLTALK2_PREF_FILES, build_pref, render_pair
from fishgpt.data.shards import load_manifest, verify
from fishgpt.data.tokenizer import decode
from fishgpt.model import FishGPT
from fishgpt.train.align import (
    AlignConfig,
    PrefStream,
    collate_pref_batches,
    preference_loss,
    sequence_logprobs,
)
from train import main as train_main, parse as train_parse, pref_split, train_config

TINY = dict(
    vocab_size=49152, hidden_size=32, num_layers=4, intermediate_size=64,
    num_attention_heads=2, num_key_value_heads=1, head_dim=16,
    linear_num_key_heads=2, linear_num_value_heads=2,
    linear_key_head_dim=16, linear_value_head_dim=16, chunk_size=8, mtp_num_layers=0,
)
SMALL_ALIGN = [
    "--seq-len", "64", "--micro-batch", "2", "--batch-tokens", "256",
    "--warmup-steps", "1", "--eval-every", "4", "--eval-batches", "2",
    "--log-every", "2", "--device", "cpu", "--no-samples",
]


def _make_pref_store(tmp_path: Path, n_pairs: int = 36) -> LocalStore:
    src_dir = tmp_path / "pref_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    pq_file = src_dir / "pref.parquet"
    chosen_rows, rejected_rows, kw_rows, src_rows = [], [], [], []
    for i in range(n_pairs):
        prompt = [
            {"role": "user", "content": f"Turn one question {i}"},
            {"role": "assistant", "content": f"Earlier reply {i}"},
            {"role": "user", "content": f"Follow up {i}: explain briefly."},
        ]
        c_text = f"<think>scratch {i}</think>\nClear helpful answer number {i}." if i % 3 == 0 else f"Clear helpful answer number {i}."
        r_text = f"Bad unhelpful answer {i}."
        chosen_rows.append([*prompt, {"role": "assistant", "content": c_text}])
        rejected_rows.append([*prompt, {"role": "assistant", "content": r_text}])
        kw_rows.append({"enable_thinking": False})
        src_rows.append("tulu3_pref")
    pq.write_table(
        pa.table({"chosen": chosen_rows, "rejected": rejected_rows, "chat_template_kwargs": kw_rows, "source": src_rows}),
        pq_file,
    )

    def fetch(filename: str, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / Path(filename).name
        shutil.copyfile(pq_file, out)
        return out

    store = LocalStore(tmp_path / "repo")
    build_pref(
        store,
        tmp_path / "pref_work",
        fetch=fetch,
        files=["pref.parquet"],
        max_seq_len=256,
        test_fraction=0.25,
        log=lambda *a: None,
    )
    return store


def test_render_pair_masks_only_final_assistant_turn_and_strips_think():
    chosen = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello there!"},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "<think>2+2=4</think>\nFour."},
    ]
    rejected = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello there!"},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "Five."},
    ]
    rp = render_pair(chosen, rejected, max_seq_len=256)
    c_scored = decode(rp.chosen.ids[rp.chosen.mask == 1].tolist())
    r_scored = decode(rp.rejected.ids[rp.rejected.mask == 1].tolist())
    assert c_scored == "Four.<|im_end|>"
    assert r_scored == "Five.<|im_end|>"
    assert "Hello there!" not in c_scored  # earlier assistant turn stays masked out
    assert "<think>" not in decode(rp.chosen.ids.tolist())


def test_render_pair_rejects_invalid_pairs():
    base = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Good"}]
    with pytest.raises(BadConversation, match="prefix mismatch"):
        render_pair(base, [{"role": "user", "content": "Different"}, {"role": "assistant", "content": "Bad"}])
    with pytest.raises(BadConversation, match="identical replies"):
        render_pair(base, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Good"}])
    with pytest.raises(BadConversation, match="empty final assistant turn"):
        render_pair(base, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "   "}])
    with pytest.raises(BadConversation, match="final turn not assistant"):
        render_pair(base, [{"role": "user", "content": "Hi"}, {"role": "user", "content": "Oops"}])
    with pytest.raises(BadConversation, match="malformed think tags"):
        render_pair(base, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "<think>unclosed"}])
    with pytest.raises(BadConversation, match="too long"):
        render_pair(
            [{"role": "user", "content": "word " * 80}, {"role": "assistant", "content": "Good"}],
            [{"role": "user", "content": "word " * 80}, {"role": "assistant", "content": "Bad"}],
            max_seq_len=32,
        )


def test_build_pref_and_verify_with_parquet_and_jsonl(tmp_path):
    assert len(SMOLTALK2_PREF_FILES) == 3
    pq_file = tmp_path / "smol_pref.parquet"
    rows_c = [[{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"Good {i}"}] for i in range(16)]
    rows_r = [[{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"Bad {i}"}] for i in range(16)]
    # Add one duplicate-reply pair that must be dropped:
    rows_c.append([{"role": "user", "content": "Same"}, {"role": "assistant", "content": "Tie"}])
    rows_r.append([{"role": "user", "content": "Same"}, {"role": "assistant", "content": "Tie"}])
    pq.write_table(pa.table({"chosen": rows_c, "rejected": rows_r}), pq_file)

    extra = tmp_path / "custom.jsonl"
    extra_rows = [
        # Prompt + string reply format:
        {"prompt": "Explain gravity", "chosen": "Mass curves spacetime.", "rejected": "Things fall down.", "source": "glimmer"},
        # Chat-list format:
        {
            "chosen": [{"role": "user", "content": "Say hi"}, {"role": "assistant", "content": "Hello!"}],
            "rejected": [{"role": "user", "content": "Say hi"}, {"role": "assistant", "content": "..."}],
            "source": "glimmer",
        },
    ]
    extra.write_text("\n".join(json.dumps(r) for r in extra_rows) + "\n")

    def fetch(filename: str, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / Path(filename).name
        shutil.copyfile(pq_file, out)
        return out

    store = LocalStore(tmp_path / "repo")
    m = build_pref(
        store,
        tmp_path / "w",
        fetch=fetch,
        files=["smol_pref.parquet"],
        extra_jsonl=[extra],
        max_seq_len=256,
        test_fraction=0.25,
        log=lambda *a: None,
    )
    assert m["format"] == "fishgpt-pref-v1"
    total_pairs = m["splits"]["train"]["pairs"] + m["splits"]["test"]["pairs"]
    assert total_pairs == 18  # 16 parquet + 2 custom JSONL; 1 identical-reply pair dropped
    assert m["splits"]["train"]["dropped"] == {"identical replies": 1}
    assert load_manifest(store, tmp_path / "chk", "pref")["format"] == "fishgpt-pref-v1"

    report = verify(store, tmp_path / "ver", pretrain_prefix=None, chat_prefix=None, pref_prefix="pref")
    assert "all checksums match" in report and "pref train:" in report and "CHOSEN" in report and "REJECTED" in report


def test_pref_stream_packing_collate_and_exact_resume(tmp_path):
    store = _make_pref_store(tmp_path, n_pairs=32)
    m = load_manifest(store, tmp_path / "m", "pref")
    split = pref_split(store, tmp_path / "d", m["splits"]["train"])
    s1 = PrefStream(*split, seq_len=128, rows=2, seed=7)
    s2 = PrefStream(*split, seq_len=128, rows=2, seed=7)

    b0 = s1.next_batch()
    assert b0.c_ids.shape == b0.r_ids.shape == (2, 128)
    assert b0.n_pairs >= 2
    # Every real pair id 0..n_pairs-1 appears on both sides:
    assert set(b0.c_pair_ids[b0.c_pair_ids < b0.n_pairs].tolist()) == set(range(b0.n_pairs))
    assert set(b0.r_pair_ids[b0.r_pair_ids < b0.n_pairs].tolist()) == set(range(b0.n_pairs))

    # Collate keeps pair IDs disjoint across concatenated batches:
    b1 = s1.next_batch()
    merged = collate_pref_batches([b0, b1])
    assert merged.n_pairs == b0.n_pairs + b1.n_pairs
    assert merged.c_ids.shape == (4, 128)
    assert set(merged.c_pair_ids[merged.c_pair_ids < merged.n_pairs].tolist()) == set(range(merged.n_pairs))

    # Resume produces identical batches:
    saved = s1.state_dict()
    nxt_a = s1.next_batch()
    s2.load_state_dict(saved)
    nxt_b = s2.next_batch()
    assert torch.equal(nxt_a.c_ids, nxt_b.c_ids) and torch.equal(nxt_a.r_ids, nxt_b.r_ids)
    assert torch.equal(nxt_a.c_pair_ids, nxt_b.c_pair_ids) and nxt_a.n_pairs == nxt_b.n_pairs


def test_sequence_logprobs_matches_unpacked_naive_log_softmax(tmp_path):
    torch.manual_seed(0)
    model = FishGPT(FishConfig(**TINY)).eval()
    store = _make_pref_store(tmp_path, n_pairs=20)
    m = load_manifest(store, tmp_path / "m", "pref")
    c_tok, c_mask, c_off, r_tok, r_mask, r_off = pref_split(store, tmp_path / "d", m["splits"]["train"])
    stream = PrefStream(c_tok, c_mask, c_off, r_tok, r_mask, r_off, seq_len=128, rows=2, seed=0, shuffle=False)
    batch = stream.next_batch()

    sum_lp, cnt, _ = sequence_logprobs(
        model, batch.c_ids, batch.c_mask, batch.c_pair_ids, batch.n_pairs,
        isolate_docs=True, chunk_tokens=7,
    )

    # Compare every packed pair against running the model on that single unpacked sequence alone:
    selected_packs = [stream.packs[0], stream.packs[1]]
    flat_pairs = [idx for pack_list in selected_packs for idx in pack_list]
    assert len(flat_pairs) == batch.n_pairs
    with torch.no_grad():
        for g, pair_idx in enumerate(flat_pairs):
            a, b = int(c_off[pair_idx]), int(c_off[pair_idx + 1])
            ids = torch.tensor(c_tok[a:b], dtype=torch.long).unsqueeze(0)
            msk = torch.tensor(c_mask[a:b], dtype=torch.bool).unsqueeze(0)
            logits = model(ids).logits[:, :-1].float()
            lp = F.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            want_sum = lp[msk[:, 1:]].sum().item()
            want_cnt = float(msk[:, 1:].sum().item())
            assert cnt[g].item() == want_cnt
            assert sum_lp[g].item() == pytest.approx(want_sum, abs=1e-4)


def test_preference_loss_exact_values_and_gradients():
    # SimPO exact value + gradient directions:
    c_sum = torch.tensor([-10.0, -6.0], requires_grad=True)
    r_sum = torch.tensor([-12.0, -5.0], requires_grad=True)
    c_cnt = torch.tensor([5.0, 3.0])
    r_cnt = torch.tensor([6.0, 2.5])
    loss, stats = preference_loss(c_sum, c_cnt, r_sum, r_cnt, loss_type="simpo", beta=2.0, gamma=0.5, nll_weight=0.1)
    # Pair 0: c_mean=-2.0, r_mean=-2.0 -> margin=0 -> -logsig(-0.5)
    # Pair 1: c_mean=-2.0, r_mean=-2.0 -> margin=0 -> -logsig(-0.5)
    want_pref = -math.log(1.0 / (1.0 + math.exp(0.5)))
    assert stats["pref_loss"].item() == pytest.approx(want_pref, abs=1e-5)
    assert loss.item() == pytest.approx(want_pref + 0.1 * 2.0, abs=1e-5)
    loss.backward()
    assert (c_sum.grad < 0).all()  # gradient descent increases chosen log-prob
    assert (r_sum.grad > 0).all()  # gradient descent decreases rejected log-prob

    # DPO at policy == ref -> pref_loss == log(2):
    c_sum = torch.tensor([-8.0, -4.0], requires_grad=True)
    r_sum = torch.tensor([-9.0, -3.0], requires_grad=True)
    loss_dpo, stats_dpo = preference_loss(
        c_sum, c_cnt, r_sum, r_cnt, loss_type="dpo", beta=0.1, nll_weight=0.0,
        ref_c_sum=c_sum.detach(), ref_r_sum=r_sum.detach(),
    )
    assert loss_dpo.item() == pytest.approx(math.log(2.0), abs=1e-5)
    assert stats_dpo["margin"].item() == pytest.approx(0.0, abs=1e-6)
    loss_dpo.backward()
    assert (c_sum.grad < 0).all() and (r_sum.grad > 0).all()

    # APO-zero at policy == ref -> pref_loss == sigmoid(0) + sigmoid(0) == 1.0:
    c_sum = torch.tensor([-8.0, -4.0], requires_grad=True)
    r_sum = torch.tensor([-9.0, -3.0], requires_grad=True)
    loss_apo, stats_apo = preference_loss(
        c_sum, c_cnt, r_sum, r_cnt, loss_type="apo_zero", beta=0.1, nll_weight=0.0,
        ref_c_sum=c_sum.detach(), ref_r_sum=r_sum.detach(),
    )
    assert loss_apo.item() == pytest.approx(1.0, abs=1e-5)
    loss_apo.backward()
    assert (c_sum.grad < 0).all() and (r_sum.grad > 0).all()

    # Truncated pair with cnt == 0 is cleanly skipped without NaN:
    loss_skip, _ = preference_loss(
        torch.tensor([-8.0, 0.0]), torch.tensor([4.0, 0.0]),
        torch.tensor([-9.0, 0.0]), torch.tensor([4.0, 0.0]),
        loss_type="simpo", beta=2.0, gamma=0.5, nll_weight=0.1,
    )
    assert math.isfinite(loss_skip.item())

    with pytest.raises(ValueError, match="DPO requires"):
        preference_loss(c_sum.detach(), c_cnt, r_sum.detach(), r_cnt, loss_type="dpo", beta=0.1)


def test_align_cli_defaults_and_validation():
    simpo_cfg = train_config(train_parse(["align"]))
    assert isinstance(simpo_cfg, AlignConfig) and simpo_cfg.align_loss == "simpo" and simpo_cfg.beta == 2.0
    dpo_cfg = train_config(train_parse(["align", "--align-loss", "dpo"]))
    assert dpo_cfg.align_loss == "dpo" and dpo_cfg.beta == 0.1 and dpo_cfg.needs_ref
    apo_cfg = train_config(train_parse(["align", "--align-loss", "apo_zero"]))
    assert apo_cfg.align_loss == "apo_zero" and apo_cfg.beta == 0.1 and apo_cfg.needs_ref
    with pytest.raises(ValueError, match="MTP"):
        train_config(train_parse(["align", "--mtp-weight", "0.3"]))


def test_train_align_simpo_dpo_and_apo_zero_resume_and_chatbot_load(tmp_path):
    store = _make_pref_store(tmp_path, n_pairs=40)
    cfg = FishConfig(**TINY)
    torch.manual_seed(123)
    sft_model = FishGPT(cfg)
    sft_ckpt = tmp_path / "sft_final.pt"
    torch.save(
        {"model": sft_model.state_dict(), "model_config": asdict(cfg),
         "train_config": {"stage": "chat"}, "step": 10, "eval_loss": 2.1},
        sft_ckpt,
    )

    # 1. SimPO: uninterrupted vs paused+resumed must match bit-for-bit, and final.pt loads in chatbot:
    out_a, out_b = tmp_path / "simpo_a", tmp_path / "simpo_b"
    simpo_args = ["align", "--init-from", str(sft_ckpt), "--tokens", "1024", "--align-loss", "simpo", *SMALL_ALIGN]
    assert train_main([*simpo_args, "--out", str(out_a)], store=store, work=tmp_path / "w1", model_config=cfg) == 0
    assert train_main([*simpo_args, "--out", str(out_b), "--stop-at-step", "2"], store=store, work=tmp_path / "w2", model_config=cfg) == 0
    assert train_main([*simpo_args, "--out", str(out_b)], store=store, work=tmp_path / "w2", model_config=cfg) == 0

    wa = torch.load(out_a / "final.pt", weights_only=True)["model"]
    wb = torch.load(out_b / "final.pt", weights_only=True)["model"]
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    assert not torch.equal(wa["embed_tokens.weight"], sft_model.state_dict()["embed_tokens.weight"])

    log_entries = [json.loads(line) for line in (out_a / "metrics.jsonl").read_text().splitlines()]
    assert any("margin" in e and "accuracy" in e and "chosen_nll" in e for e in log_entries)
    assert any("eval_margin" in e and "eval_accuracy" in e for e in log_entries)

    loaded, info = load_chatbot(out_a / "final.pt", "cpu")
    assert info["stage"] == "align"
    texts = list(chatbot_reply(loaded, [{"role": "user", "content": "Hi"}], temperature=0.0, max_new_tokens=4, context=4096))
    assert len(texts) >= 1

    # 2. DPO without --init-from fails cleanly:
    assert train_main(["align", "--out", str(tmp_path / "dpo_bad"), "--align-loss", "dpo", "--tokens", "1024", *SMALL_ALIGN],
                      store=store, work=tmp_path / "w3", model_config=cfg) == 1

    # 3. DPO & APO-zero resume with frozen ref anchored at sft_ckpt (exact match vs uninterrupted):
    for obj in ("dpo", "apo_zero"):
        da, db = tmp_path / f"{obj}_a", tmp_path / f"{obj}_b"
        args = ["align", "--init-from", str(sft_ckpt), "--tokens", "1024", "--align-loss", obj, *SMALL_ALIGN]
        assert train_main([*args, "--out", str(da)], store=store, work=tmp_path / f"w_{obj}_a", model_config=cfg) == 0
        assert train_main([*args, "--out", str(db), "--stop-at-step", "2"], store=store, work=tmp_path / f"w_{obj}_b", model_config=cfg) == 0
        assert train_main([*args, "--out", str(db)], store=store, work=tmp_path / f"w_{obj}_b", model_config=cfg) == 0
        ma = torch.load(da / "final.pt", weights_only=True)["model"]
        mb = torch.load(db / "final.pt", weights_only=True)["model"]
        assert all(torch.equal(ma[k], mb[k]) for k in ma)
