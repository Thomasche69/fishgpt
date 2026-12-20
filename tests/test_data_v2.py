"""Tests for v2 multi-source pretraining, WSD annealing (no_think + Glimmer JSONL), v1 purge, and chat_v2."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fishgpt.data.chat import (
    BadConversation,
    SMOLTALK2_SFT_FILES,
    build_chat_v2,
    render_clean,
    strip_think_messages,
)
from fishgpt.data.hub import LocalStore
from fishgpt.data.pretrain import (
    SourceFile,
    V1_PRETRAIN_INPUTS,
    V2_ANNEAL_INPUTS,
    V2_BASE_INPUTS,
    archive_and_purge_v1,
    stage1,
    stage2,
    tokenize_jsonl,
    tokenize_messages_parquet,
    v2_anneal_inputs,
    v2_base_inputs,
)
from fishgpt.data.shards import load_manifest, verify
from fishgpt.data.tokenizer import EOS_ID, decode


def test_v2_base_and_anneal_are_strictly_disjoint():
    for scale in (0.5, 1.0, 1.5, 2.0):
        base = {(sf.repo, sf.path) for sf in v2_base_inputs(scale)}
        anneal = {(sf.repo, sf.path) for sf in v2_anneal_inputs(scale)}
        assert not (base & anneal), f"overlap at scale={scale}: {base & anneal}"
    assert len(V1_PRETRAIN_INPUTS) == 8
    assert {sf.source for sf in V2_BASE_INPUTS} == {"fineweb-edu-dedup", "cosmopedia-v2", "finemath-4plus", "opc-code"}
    assert {sf.source for sf in V2_ANNEAL_INPUTS} == {"cosmopedia-v2", "finemath-4plus", "opc-code", "smoltalk2-nothink"}
    assert all(sf.max_think_tokens in (None, 0) for sf in V2_ANNEAL_INPUTS)


def test_tokenize_messages_parquet_strips_think_when_max_think_is_zero(tmp_path):
    rows = [
        [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "<think>2 plus 2 is 4.</think>\n4"}],
        [{"role": "user", "content": "Broken"}, {"role": "assistant", "content": "<think>unclosed"}],
        [{"role": "user", "content": "No reply"}],
        [{"role": "user", "content": "Plain"}, {"role": "assistant", "content": "Direct answer."}],
    ]
    p = tmp_path / "nothink.parquet"
    pq.write_table(pa.table({"messages": rows}), p)
    tok_p, off_p, stats = tokenize_messages_parquet(p, tmp_path / "out", "nothink", max_tokens=200, max_think_tokens=0)
    tokens, offsets = np.fromfile(tok_p, dtype="<u2"), np.load(off_p)
    assert stats["documents"] == 2 and stats["skipped_empty"] == 2
    assert len(offsets) == 3 and (tokens == EOS_ID).sum() == 2
    first = decode(tokens[offsets[0] : offsets[1] - 1].tolist())
    assert "<think>" not in first and "4" in first


def test_tokenize_jsonl_for_annealing(tmp_path):
    p = tmp_path / "glimmer_knowledge.jsonl"
    rows = [
        {"id": "k1", "text": "Why is the sky blue?\n\nRayleigh scattering scatters shorter blue wavelengths more."},
        {"id": "k2", "messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "<think>4</think>\n4"}]},
        {"id": "k3", "text": ""},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    tok_p, off_p, stats = tokenize_jsonl(p, tmp_path / "out", "glimmer", max_tokens=256)
    tokens, offsets = np.fromfile(tok_p, dtype="<u2"), np.load(off_p)
    assert stats["documents"] == 2 and stats["skipped_empty"] == 1
    assert "<think>" not in decode(tokens.tolist())
    assert (tokens == EOS_ID).sum() == 2


def test_local_mix_uploads_only_final_shards_and_supports_anneal_with_jsonl(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    p1 = src_dir / "math.parquet"
    p2 = src_dir / "glimmer.jsonl"
    pq.write_table(pa.table({"text": [f"equation {i} equals {i * 2}" for i in range(40)]}), p1)
    p2.write_text("\n".join(json.dumps({"id": f"k{i}", "text": f"Concept {i}: clean textbook explanation {i}."})
                            for i in range(40)) + "\n")
    inputs = [
        SourceFile("finemath-4plus", "org/finemath", "sha1", "math.parquet", kind="text"),
        SourceFile("glimmer-distill", "local", "local", str(p2), kind="jsonl", max_tokens=256),
    ]

    def fetch(sf: SourceFile, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / Path(sf.path).name
        shutil.copyfile(src_dir / sf.path, out)
        return out

    store = LocalStore(tmp_path / "repo")
    work = tmp_path / "work"
    stage1(store, work, inputs=inputs, fetch=fetch, upload=False, log=lambda *a: None)
    assert store.list_files("tokenized") == []  # nothing uploaded to HF tokenized/!

    m = stage2(store, work, inputs=inputs, val_tokens=80, shard_tokens=200, prefix="anneal",
               local_tokenized=True, log=lambda *a: None)
    assert m["prefix"] == "anneal"
    assert set(m["splits"]["train"]["tokens_per_source"]) == {"finemath-4plus", "glimmer-distill"}
    assert load_manifest(store, tmp_path / "check", "anneal")["prefix"] == "anneal"
    report = verify(store, tmp_path / "verify", pretrain_prefix="anneal", chat_prefix=None)
    assert "all checksums match" in report and "anneal train:" in report


def test_archive_and_purge_v1_preserves_manifests_before_deleting_shards(tmp_path):
    store = LocalStore(tmp_path / "repo")
    for path, content in [
        ("pretrain/manifest.json", '{"v": 1}'),
        ("pretrain/run_log.json", '[{"cmd": "mix"}]'),
        ("pretrain/train/00000.bin", "binary-shard"),
        ("tokenized/src0/a.tokens.bin", "temp"),
        ("chat/manifest.json", '{"chat": 1}'),
        ("runs/chat-fish_s/final.pt", "weights"),
    ]:
        f = tmp_path / "tmp_file"
        f.write_text(content)
        store.upload(f, path)

    archived = archive_and_purge_v1(store, tmp_path / "w", log=lambda *a: None)
    assert set(archived) == {
        "history/v1/pretrain-manifest.json",
        "history/v1/pretrain-run_log.json",
        "history/v1/chat-manifest.json",
    }
    assert store.list_files("pretrain") == []
    assert store.list_files("tokenized") == []
    assert store.exists("chat/manifest.json")
    assert store.exists("runs/chat-fish_s/final.pt")
    assert (store.root / "history/v1/pretrain-manifest.json").read_text() == '{"v": 1}'


def test_clean_no_think_rendering_strips_think_and_checks_length():
    r = render_clean(
        [{"role": "user", "content": "1+1?"}, {"role": "assistant", "content": "<think>1+1=2</think>\n2"}],
        max_seq_len=256,
    )
    assert "<think>" not in decode(r.ids.tolist())
    assert decode(r.ids[r.mask == 1].tolist()) == "2<|im_end|>"

    with pytest.raises(BadConversation, match="malformed think tags"):
        strip_think_messages([{"role": "assistant", "content": "<think>oops"}])
    with pytest.raises(BadConversation, match="too long"):
        render_clean(
            [{"role": "user", "content": "word " * 80}, {"role": "assistant", "content": "ok"}],
            max_seq_len=40,
        )


def test_build_chat_v2_defaults_to_pure_no_think_and_merges_glimmer_jsonl(tmp_path):
    assert len(SMOLTALK2_SFT_FILES) == 19 and all(not is_think for _, is_think in SMOLTALK2_SFT_FILES)
    pq_dir = tmp_path / "smol2"
    pq_dir.mkdir()
    pq_file = pq_dir / "sample.parquet"
    rows_msgs = [
        [{"role": "user", "content": f"Hi {i}"}, {"role": "assistant", "content": f"Hello {i}!"}]
        for i in range(25)
    ] + [
        # Stray <think> block gets cleanly stripped in pure no_think mode:
        [{"role": "user", "content": f"Solve {i}"}, {"role": "assistant", "content": f"<think>hidden {i}</think>\nAnswer is {i}"}]
        for i in range(15)
    ] + [
        # Dropped for malformed unclosed think tag:
        [{"role": "user", "content": "Broken"}, {"role": "assistant", "content": "<think>unclosed"}]
    ]
    kw = [{"enable_thinking": False}] * 41
    src = ["magpie"] * 25 + ["openthoughts_no_think"] * 16
    pq.write_table(pa.table({"messages": rows_msgs, "chat_template_kwargs": kw, "source": src}), pq_file)

    extra = tmp_path / "glimmer_knowledge.jsonl"
    extra_rows = [
        {"id": f"g-{i}", "domain": "knowledge", "mode": "no_think",
         "messages": [{"role": "user", "content": f"Explain {i}"}, {"role": "assistant", "content": f"Concept {i} explained clearly."}]}
        for i in range(10)
    ]
    extra.write_text("\n".join(json.dumps(r) for r in extra_rows) + "\n")

    def fetch(filename: str, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        out = dest / Path(filename).name
        shutil.copyfile(pq_file, out)
        return out

    store = LocalStore(tmp_path / "repo")
    m = build_chat_v2(
        store,
        tmp_path / "w",
        fetch=fetch,
        files=[("sample.parquet", False)],
        extra_jsonl=[extra],
        max_seq_len=512,
        test_fraction=0.2,
        log=lambda *a: None,
    )
    assert m["allow_think"] is False
    total_convs = m["splits"]["train"]["conversations"] + m["splits"]["test"]["conversations"]
    assert total_convs == 50  # 25 + 15 + 10 kept; 1 malformed dropped
    assert m["splits"]["train"]["think_conversations"] == 0 and m["splits"]["test"]["think_conversations"] == 0
    assert m["splits"]["train"]["dropped"] == {"malformed think tags": 1}
    assert "distill:knowledge" in (set(m["splits"]["train"]["per_source"]) | set(m["splits"]["test"]["per_source"]))

    # Confirm zero `<think>` tags made it into the binary tokens:
    train_toks = np.fromfile(store.root / "chat_v2" / "train.tokens.bin", dtype="<u2")
    assert "<think>" not in decode(train_toks.tolist())

    report = verify(store, tmp_path / "verify", pretrain_prefix=None, chat_prefix="chat_v2")
    assert "all checksums match" in report and "chat_v2 train:" in report


def test_prepare_data_cli_v2_purge_and_verify(monkeypatch, tmp_path):
    import prepare_data

    store = LocalStore(tmp_path / "repo")
    f = tmp_path / "m.json"
    f.write_text('{"v": 1}')
    store.upload(f, "pretrain/manifest.json")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=200e9, used=0, free=200e9))
    assert prepare_data.main(["purge-v1"], store=store, work=tmp_path / "w") == 0
    assert store.exists("history/v1/pretrain-manifest.json")
    assert store.list_files("pretrain") == []
