"""Phase A upgrades: packed document isolation, 2-stage WSD, ShardPrefetcher, Liger fallback, G4 check 9."""

import json
import threading
import time
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fishgpt.config import FishConfig
from fishgpt.data.hub import LocalStore
from fishgpt.model import (
    IGNORE,
    FishGPT,
    chunked_cross_entropy,
    cu_seqlens_from_doc_ids,
    doc_ids_from_eos,
    positions_from_doc_ids,
)
from fishgpt.train.loader import ChatStream, PretrainStream, ShardPrefetcher
from fishgpt.train.loop import TrainConfig, _check_same, accumulate_gradients, n_targets
from test_data import fake_dataset  # noqa: F401  (a pytest fixture)
from train import main as train_main

TINY = dict(
    vocab_size=97,
    hidden_size=32,
    num_layers=4,
    full_attention_interval=4,
    intermediate_size=64,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=16,
    linear_num_key_heads=2,
    linear_num_value_heads=2,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    chunk_size=8,
    mtp_num_layers=1,
)

TINY_CLI = dict(TINY, vocab_size=49152)
SMALL_RUN = ["--seq-len", "32", "--micro-batch", "2", "--batch-tokens", "128", "--warmup-steps", "1",
             "--eval-every", "5", "--eval-batches", "2", "--log-every", "1", "--device", "cpu"]


def test_doc_id_helpers():
    # EOS=0 ends a document; the next token starts a new segment.
    ids = torch.tensor([[5, 6, 0, 7, 8, 9, 0, 2], [0, 3, 4, 5, 0, 0, 6, 7]])
    doc_ids = doc_ids_from_eos(ids, eos_id=0)
    assert doc_ids.tolist() == [[0, 0, 0, 1, 1, 1, 1, 2], [0, 1, 1, 1, 1, 2, 3, 3]]
    pos = positions_from_doc_ids(doc_ids)
    assert pos.tolist() == [[0, 1, 2, 0, 1, 2, 3, 0], [0, 0, 1, 2, 3, 0, 0, 1]]
    cu = cu_seqlens_from_doc_ids(doc_ids)
    assert cu.tolist() == [0, 3, 7, 8, 9, 13, 14, 16]


@pytest.mark.parametrize("backend", ["chunked", "recurrent"])
@pytest.mark.parametrize("is_moe", [False, True])
def test_doc_isolation_exact_standalone_equivalence_and_zero_leak(backend, is_moe):
    """Packing [docA | docB] with doc_ids must produce EXACTLY the same main logits AND MTP logits
    for docB as running docB standalone, and zero gradient flow from docB's loss back into docA."""
    extra = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                 shared_expert_intermediate_size=16) if is_moe else {}
    torch.manual_seed(7)
    model = FishGPT(FishConfig(**TINY, delta_backend=backend, **extra)).double().eval()
    # Non-trivial weights on conv1d, norms, and experts so any leak shows up loudly.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("conv1d", "mlp.", "mtp.")):
                p.normal_(0, 0.25)

    doc_a = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88, 9, 10, 0]])  # len 11, ends with EOS=0
    doc_b = torch.tensor([[15, 25, 35, 45, 55, 65, 75, 85, 19, 29, 39, 49, 0]])  # len 13
    packed = torch.cat([doc_a, doc_b], dim=1)
    doc_ids = doc_ids_from_eos(packed, eos_id=0)
    cu = cu_seqlens_from_doc_ids(doc_ids)

    with torch.no_grad():
        packed_out = model(packed, return_mtp=True, doc_ids=doc_ids, cu_seqlens=cu)
        standalone_out = model(doc_b, return_mtp=True)

    split = doc_a.shape[1]
    torch.testing.assert_close(packed_out.logits[:, split:], standalone_out.logits, atol=1e-11, rtol=1e-11)
    # MTP slot split+k combines h[split+k] (docB) + embed[split+k+1] (docB); must match standalone!
    torch.testing.assert_close(packed_out.mtp_logits[:, split:], standalone_out.mtp_logits, atol=1e-11, rtol=1e-11)

    # Perturb docA completely: docB logits, MTP logits, AND docB-only loss gradients must not see docA.
    doc_a_alt = torch.tensor([[91, 82, 73, 64, 55, 46, 37, 28, 19, 12, 0]])
    packed_alt = torch.cat([doc_a_alt, doc_b], dim=1)
    with torch.no_grad():
        alt_out = model(packed_alt, return_mtp=True, doc_ids=doc_ids, cu_seqlens=cu)
    assert torch.equal(packed_out.logits[:, split:], alt_out.logits[:, split:])
    assert torch.equal(packed_out.mtp_logits[:, split:], alt_out.mtp_logits[:, split:])

    # Gradient isolation: backprop next-token + MTP loss over docB only -> docA input embeddings receive
    # exact 0 gradient. (Disable MoE batch-wide balance_loss so only docB's language-model loss flows.)
    model.config.router_aux_loss_coef = 0.0
    model.train()
    emb_grads = []

    def _capture_grad(_m, _inp, out):
        out.register_hook(lambda g: emb_grads.append(g.detach().clone()))

    hook = model.embed_tokens.register_forward_hook(_capture_grad)
    try:
        mask = torch.zeros_like(packed, dtype=torch.bool)
        mask[:, split:] = True
        loss, _ = model.loss(packed, mtp_weight=0.3, loss_mask=mask, doc_ids=doc_ids, cu_seqlens=cu)
        loss.backward()
    finally:
        hook.remove()
    # embed_tokens is called once in _trunk (len 24) and once in _mtp_hidden (len 23, starting at token 1).
    trunk_emb_grad = next(g for g in emb_grads if g.shape[1] == packed.shape[1])
    assert trunk_emb_grad[:, :split].abs().max().item() == 0.0
    assert trunk_emb_grad[:, split:].abs().max().item() > 0.0


def test_doc_isolation_masks_cross_document_targets_in_loss_and_n_targets():
    torch.manual_seed(0)
    model = FishGPT(FishConfig(**TINY)).eval()
    # Two documents of length 6 each in a 12-token row.
    ids = torch.tensor([[1, 2, 3, 4, 5, 0, 6, 7, 8, 9, 10, 0]])
    doc_ids = doc_ids_from_eos(ids, eos_id=0)
    # Without isolation: 11 next-token targets. With isolation: position 5->6 crosses boundary, so 10 targets.
    assert n_targets(ids, None, None) == 11
    assert n_targets(ids, None, doc_ids) == 10
    loss, parts = model.loss(ids, mtp_weight=0.3, doc_ids=doc_ids)
    assert torch.isfinite(loss) and torch.isfinite(parts["mtp"])


def test_streams_return_accurate_doc_ids(tmp_path):
    from fishgpt.data.tokenizer import EOS_ID

    # PretrainStream: doc_ids increments right after EOS_ID.
    raw = np.array([10, 11, EOS_ID, 20, 21, 22, EOS_ID, 30, 31, 32, 33, EOS_ID, 40, 41, 42, 43], dtype="<u2")
    p = tmp_path / "s0.bin"
    raw.tofile(p)
    stream = PretrainStream([len(raw)], lambda _: p, seq_len=8, rows=1, return_doc_ids=True)
    ids, mask, doc_ids = stream.next_batch()
    assert mask is None and doc_ids.shape == ids.shape
    assert torch.equal(doc_ids, doc_ids_from_eos(ids, eos_id=EOS_ID))

    # ChatStream: keeps multi-turn conversation (even containing EOS_ID!) in ONE doc_id,
    # increments doc_id between packed conversations, and isolates trailing padding.
    conv1 = np.array([1, 2, EOS_ID, 3, 4], dtype="<u2")  # len 5, deliberately includes EOS_ID mid-conversation
    conv2 = np.array([5, 6, 7], dtype="<u2")             # len 3
    tokens = np.concatenate([conv1, conv2])
    masks = np.array([0, 1, 0, 0, 1, 0, 1, 1], dtype=np.uint8)
    offsets = np.array([0, 5, 8], dtype=np.int64)
    cstream = ChatStream(tokens, masks, offsets, seq_len=12, rows=1, seed=0, return_doc_ids=True)
    c_ids, c_mask, c_docs = cstream.next_batch()
    assert c_ids.shape == (1, 12) and c_docs.shape == (1, 12)
    # 5 + 3 = 8 real tokens packed, 4 padding tokens -> 2 distinct real conv IDs + isolated padding IDs.
    row_docs = c_docs[0].tolist()
    assert len(set(row_docs[:8])) == 2
    assert c_mask[0, 8:].sum().item() == 0
    assert set(row_docs[:8]).isdisjoint(set(row_docs[8:]))


def test_shard_prefetcher_sliding_window_and_eviction(tmp_path):
    """ShardPrefetcher downloads only the lookahead window upfront, evicts finished shards, and
    respects a shared hub_lock."""
    import hashlib

    remote = LocalStore(tmp_path / "remote")
    entries = []
    for i in range(6):
        src = tmp_path / f"src_{i}.bin"
        data = np.arange(i * 100, i * 100 + 32, dtype="<u2")
        data.tofile(src)
        key = f"pretrain/train/shard-{i:05d}.bin"
        remote.upload(src, key)
        entries.append({"file": key, "bytes": src.stat().st_size, "sha256": hashlib.sha256(src.read_bytes()).hexdigest()})

    downloaded = []
    lock = threading.Lock()
    lock_held_during_download = []

    class TrackingStore(LocalStore):
        def download(self, path, dest):
            acquired = lock.acquire(blocking=False)
            if acquired:
                lock.release()
            lock_held_during_download.append(not acquired)
            downloaded.append(path)
            return super().download(path, dest)

    store = TrackingStore(remote.root)
    cache = tmp_path / "cache"
    prefetcher = ShardPrefetcher(store, cache, entries, prefetch=2, hub_lock=lock)
    try:
        p0 = prefetcher.fetch(0)
        assert np.fromfile(p0, dtype="<u2")[0] == 0
        time.sleep(0.05)
        # Only shard 0 + lookahead (prefetch=2 -> 0 and 1) should have been fetched, NOT all 6.
        assert len(downloaded) <= 2

        seen_first = [0]
        for idx in range(1, 6):
            path = prefetcher.fetch(idx)
            seen_first.append(int(np.fromfile(path, dtype="<u2")[0]))
        assert seen_first == [i * 100 for i in range(6)]
        # Earlier shards (0, 1, 2, 3) should have been evicted once we reached shard 5.
        remaining = list((cache / "pretrain" / "train").glob("*.bin"))
        assert len(remaining) <= 3
        assert all(lock_held_during_download)
    finally:
        prefetcher.close()


def test_chunked_cross_entropy_fallback_and_all_ignore():
    torch.manual_seed(0)
    h = torch.randn(2, 6, 16, requires_grad=True)
    w = torch.randn(31, 16, requires_grad=True)
    targets = torch.randint(0, 31, (2, 6))
    targets[0, :3] = IGNORE

    loss = chunked_cross_entropy(h, w, targets, chunk_tokens=4, use_liger=True)
    ref = F.cross_entropy(F.linear(h, w).reshape(-1, 31), targets.reshape(-1), ignore_index=IGNORE)
    torch.testing.assert_close(loss, ref)

    all_ign = torch.full((2, 6), IGNORE, dtype=torch.long)
    zero = chunked_cross_entropy(h, w, all_ign, chunk_tokens=4, use_liger=True)
    assert zero.item() == 0.0 and torch.isfinite(zero)


def test_accumulate_gradients_skips_zero_target_microbatch():
    torch.manual_seed(0)
    model = FishGPT(FishConfig(**TINY))
    ids = torch.randint(1, 97, (2, 16))
    empty_mask = torch.zeros_like(ids, dtype=torch.bool)
    real_mask = torch.ones_like(ids, dtype=torch.bool)
    # Mix a zero-target micro-batch with a real one; result must be finite and identical to real alone.
    m1 = FishGPT(FishConfig(**TINY))
    m1.load_state_dict(model.state_dict())
    loss_mix, n_mix, _ = accumulate_gradients(model, [(ids, empty_mask), (ids, real_mask)], 0.0, torch.device("cpu"))
    loss_real, n_real, _ = accumulate_gradients(m1, [(ids, real_mask)], 0.0, torch.device("cpu"))
    assert n_mix == n_real
    torch.testing.assert_close(loss_mix, loss_real)
    for (_, p1), (_, p2) in zip(model.named_parameters(), m1.named_parameters()):
        if p1.grad is not None:
            torch.testing.assert_close(p1.grad, p2.grad)


def test_old_checkpoint_without_phase_a_fields_resumes():
    cfg = TrainConfig(seq_len=16, micro_batch=2, batch_tokens=64, epochs=1.0)
    model = FishGPT(FishConfig(**TINY))
    old_train = {k: v for k, v in asdict(cfg).items() if k not in ("lr_schedule", "isolate_docs", "prefetch_shards")}
    old_model = {k: v for k, v in asdict(model.config).items() if k != "router_z_loss_coef"}
    _check_same(cfg, model, {"train_config": old_train, "model_config": old_model})


def test_cli_two_stage_wsd_rope_theta_isolate_docs_and_prefetch(tmp_path, fake_dataset):  # noqa: F811
    class CountingStore(LocalStore):
        def __init__(self, root):
            super().__init__(root)
            self.downloaded = []

        def download(self, path, dest):
            self.downloaded.append(path)
            return super().download(path, dest)

    store = CountingStore(fake_dataset.root)
    s1 = tmp_path / "stage1"
    args_s1 = [
        "pretrain", "--out", str(s1), "--data-prefix", "pretrain", "--tokens", "640",
        "--lr-schedule", "constant", "--rope-theta", "100000", "--isolate-docs",
        "--prefetch-shards", "2", "--mtp-weight", "0.3", "--no-samples", *SMALL_RUN,
    ]
    assert train_main([*args_s1, "--stop-at-step", "1"], store=store, work=tmp_path / "w1",
                      model_config=FishConfig(**TINY_CLI)) == 0
    # With --prefetch-shards 2, step 1 did NOT download all 6 train shards upfront!
    train_dls = {f for f in store.downloaded if f.startswith("pretrain/train/")}
    assert 1 <= len(train_dls) < 6

    # Finish Stage 1.
    assert train_main(args_s1, store=store, work=tmp_path / "w1", model_config=FishConfig(**TINY_CLI)) == 0
    s1_entries = [e for e in map(json.loads, (s1 / "metrics.jsonl").read_text().splitlines()) if "loss" in e]
    # Stage 1 LR holds constant at peak after warmup.
    assert s1_entries[-1]["lr"] == pytest.approx(s1_entries[-2]["lr"])
    s1_final = torch.load(s1 / "final.pt", weights_only=True)
    assert s1_final["model_config"]["rope_theta"] == pytest.approx(100_000.0)

    # Stage 2 decay initialized from Stage 1 final.pt: drops MTP head cleanly & supports rope_theta ABF bump.
    s2 = tmp_path / "stage2"
    args_s2 = [
        "pretrain", "--out", str(s2), "--data-prefix", "pretrain", "--init-from", str(s1 / "final.pt"),
        "--tokens", "640", "--lr-schedule", "decay", "--rope-theta", "1000000", "--isolate-docs",
        "--prefetch-shards", "0", "--no-samples", *SMALL_RUN,
    ]
    assert train_main(args_s2, store=fake_dataset, work=tmp_path / "w2",
                      model_config=FishConfig(**{**TINY_CLI, "mtp_num_layers": 0})) == 0
    s2_entries = [e for e in map(json.loads, (s2 / "metrics.jsonl").read_text().splitlines()) if "loss" in e]
    assert s2_entries[-1]["lr"] < s2_entries[1]["lr"]
    s2_final = torch.load(s2 / "final.pt", weights_only=True)
    assert s2_final["model_config"]["rope_theta"] == pytest.approx(1_000_000.0)
    assert not any(k.startswith("mtp.") for k in s2_final["model"])


def test_gpu_check_9_cpu_smoke(monkeypatch, capsys):
    import gpu_check

    assert gpu_check.check_phase_a_models("cpu")
    out = capsys.readouterr().out
    assert "dense + doc_ids + MTP" in out and "moe + dense MTP + z-loss" in out and "<--" not in out

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    gpu_check.main(["9"])
    assert "No CUDA GPU" in capsys.readouterr().out
