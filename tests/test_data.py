"""Checks for the training-data pipeline (docs/superpowers/specs/2026-11-30-fishgpt-data-design.md).

Everything runs on tiny fake inputs in a temporary folder; the `slow` tests read small pieces of
the real datasets over the network.
"""

import json
import random
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fishgpt.config import fish_l, fish_m, fish_s, qwen35_08b
from fishgpt.data.chat import BadConversation, build_chat, fetch_chat_file, render
from fishgpt.data import hub
from fishgpt.data.hub import HubError, HubStore, LocalStore, redact
from fishgpt.data.shards import VerifyError, verify
from fishgpt.data.pretrain import (
    CORPUS_REPO,
    CORPUS_REVISION,
    PRETRAIN_INPUTS,
    shuffle_order,
    stage1,
    stage2,
    tokenize_parquet,
)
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
    assert fish_s().vocab_size == fish_m().vocab_size == fish_l().vocab_size == 49152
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


class HiddenRepoApi:
    """Behaves like HfApi on a repo the token can't see (rejected token, wrong name): the real
    file_exists quietly answers False there, while every other call fails with `status`."""

    def __init__(self, status):
        self.status = status

    def file_exists(self, *args, **kwargs):
        return False

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise FakeHTTPError(self.status)

        return fail


@pytest.mark.parametrize("status, words", [(401, "doesn't accept"), (404, "not found, or not visible")])
def test_hub_exists_reports_a_repo_it_cannot_see(status, words):  # Review focus 4
    store = HubStore("someone/fishgpt-data", token="hf_SECRET123", api=HiddenRepoApi(status))
    with pytest.raises(HubError, match=words):
        store.exists("pretrain/manifest.json")


class OneFileApi:
    """A visible repo holding one 3-byte file, x/a.bin."""

    def get_paths_info(self, repo_id, paths, repo_type):
        return [SimpleNamespace(path=p, size=3) for p in paths if p == "x/a.bin"]


def test_hub_exists_and_size_on_a_visible_repo():
    store = HubStore("someone/fishgpt-data", token="hf_SECRET123", api=OneFileApi())
    assert store.exists("x/a.bin") and store.size("x/a.bin") == 3
    assert not store.exists("x/b.bin") and store.size("x/b.bin") is None


class WriteCheckApi:
    def __init__(self, status=None):
        self.status, self.calls = status, []

    def auth_check(self, repo_id, **kwargs):
        self.calls.append((repo_id, kwargs))
        if self.status:
            raise FakeHTTPError(self.status)


def test_hub_write_check():
    api = WriteCheckApi()
    HubStore("someone/fishgpt-data", token="hf_SECRET123", api=api).check_write()
    assert api.calls == [("someone/fishgpt-data", {"repo_type": "dataset", "write": True})]


@pytest.mark.parametrize("status", [403, 404])  # the Hub answers a token without write access with either
def test_hub_write_check_explains_a_read_only_token(status):
    store = HubStore("someone/fishgpt-data", token="hf_SECRET123", api=WriteCheckApi(status))
    with pytest.raises(HubError, match="can't write to someone/fishgpt-data") as e:
        store.check_write()
    assert "hf_SECRET123" not in str(e.value)


def test_hub_store_strips_the_token_and_hides_it(monkeypatch):  # a secret saved with a trailing newline
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token: SimpleNamespace(token=token))
    assert HubStore("someone/fishgpt-data", token="hf_SECRET123\n").api.token == "hf_SECRET123"
    store = HubStore("someone/fishgpt-data", token="hf_SECRET123\r\n", api=FailingApi(401))
    with pytest.raises(HubError) as e:
        store.size("x/a.bin")
    assert "hf_SECRET123" not in str(e.value)
    assert redact("Bearer hf_SECRET123 refused", "hf_SECRET123\n") == "Bearer *** refused"


class SometimesFailingApi:
    """upload_file fails with make_error() the first `failures` times, then works."""

    def __init__(self, make_error, failures):
        self.make_error, self.failures, self.uploads = make_error, failures, 0

    def upload_file(self, **kwargs):
        self.uploads += 1
        if self.uploads <= self.failures:
            raise self.make_error()


@pytest.mark.parametrize("make_error", [lambda: FakeHTTPError(503), lambda: ConnectionError("connection reset")])
def test_hub_retries_passing_failures(tmp_path, capsys, make_error):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    waits, api = [], SometimesFailingApi(make_error, failures=2)
    HubStore("someone/fishgpt-data", token="hf_SECRET123", api=api, sleep=waits.append).upload(f, "x/a.bin")
    assert api.uploads == 3 and waits == list(hub.RETRY_DELAYS[:2])
    assert "trying again" in capsys.readouterr().out


def test_hub_gives_up_after_its_retries_and_never_retries_a_refusal(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    waits = []
    api = SometimesFailingApi(lambda: FakeHTTPError(503), failures=99)
    with pytest.raises(HubError, match="request failed"):
        HubStore("someone/fishgpt-data", token="hf_SECRET123", api=api, sleep=waits.append).upload(f, "x/a.bin")
    assert waits == list(hub.RETRY_DELAYS) and api.uploads == len(hub.RETRY_DELAYS) + 1
    waits.clear()
    api = SometimesFailingApi(lambda: FakeHTTPError(403), failures=99)
    with pytest.raises(HubError, match="can't write"):
        HubStore("someone/fishgpt-data", token="hf_SECRET123", api=api, sleep=waits.append).upload(f, "x/a.bin")
    assert waits == [] and api.uploads == 1


# ---- pretraining, stage 1 -----------------------------------------------------------------


def write_parquet(path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": pa.array(texts, type=pa.string())}), path, row_group_size=3)


def fake_corpus(tmp_path, n_inputs=3, docs=40, sorted_input=0, long_doc_input=2):
    """Small parquet inputs shaped like the real corpus files, and a fetch() that serves them.

    Documents read "input <i> document <jjj> word word ...". The input `sorted_input` is written
    in order (like FineWeb-Edu, which is sorted by crawl and address); the others are shuffled.
    The input `long_doc_input` also gets one document of about 1,500 tokens.
    """
    inputs, calls = [], []
    for i in range(n_inputs):
        source, filename = f"src{i % 2}", f"train-{i:05d}.parquet"
        texts = [f"input {i} document {j:03d} " + "word " * (j % 7) for j in range(docs)]
        if i != sorted_input:
            random.Random(i).shuffle(texts)
        if i == long_doc_input:
            texts.append("long " * 1500)
        write_parquet(tmp_path / "corpus" / source / filename, texts)
        inputs.append((source, filename))

    def fetch(source, filename, dest):
        calls.append(filename)
        target = dest / source / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tmp_path / "corpus" / source / filename, target)
        return target

    return inputs, fetch, calls


def test_tokenize_parquet(tmp_path):
    texts = TRICKY + ["", None, "last one"]
    write_parquet(tmp_path / "in.parquet", texts)
    tokens_path, offsets_path, stats = tokenize_parquet(tmp_path / "in.parquet", tmp_path / "out", "in")
    tokens, offsets = np.fromfile(tokens_path, dtype="<u2"), np.load(offsets_path)
    kept = [t for t in texts if t]  # Review focus 1: empty and missing documents are skipped
    assert stats == {"documents": len(kept), "tokens": len(tokens), "skipped_empty": 2}
    assert offsets.dtype == np.int64 and offsets[0] == 0 and offsets[-1] == len(tokens)
    assert len(offsets) == len(kept) + 1 and (tokens == EOS_ID).sum() == len(kept)
    for i, text in enumerate(kept):
        doc = tokens[offsets[i] : offsets[i + 1]]
        assert doc[-1] == EOS_ID and decode(doc[:-1].tolist()) == text


def test_stage1_resumes_after_a_failure(tmp_path):
    store = LocalStore(tmp_path / "repo")
    inputs, fetch, calls = fake_corpus(tmp_path)

    def broken(source, filename, dest):
        if filename == inputs[1][1]:
            raise ConnectionError("runtime disconnected")
        return fetch(source, filename, dest)

    with pytest.raises(ConnectionError):
        stage1(store, tmp_path / "work", inputs, fetch=broken)
    assert store.exists("tokenized/src0/train-00000.offsets.npy")
    assert not store.exists("tokenized/src1/train-00001.offsets.npy")
    calls.clear()
    stage1(store, tmp_path / "work2", inputs, fetch=fetch)  # a fresh runtime
    assert calls == ["train-00001.parquet", "train-00002.parquet"]
    assert not list((tmp_path / "work2").rglob("*.parquet"))


def test_stage1_reuses_finished_tokenizing_after_an_upload_fails(tmp_path):
    inputs, fetch, calls = fake_corpus(tmp_path)
    store = FlakyStore(tmp_path / "repo", fail_at=1)  # the very first upload fails
    with pytest.raises(HubError):
        stage1(store, tmp_path / "work", inputs, fetch=fetch, log=lambda *a: None)
    calls.clear()
    stage1(store, tmp_path / "work", inputs, fetch=fetch, log=lambda *a: None)  # same runtime, same disk
    assert calls == ["train-00001.parquet", "train-00002.parquet"]  # input 0 is uploaded, not redone
    fresh = LocalStore(tmp_path / "fresh")
    stage1(fresh, tmp_path / "fresh-work", inputs, fetch=fetch, log=lambda *a: None)
    assert all_stage1_docs(store, tmp_path / "a", inputs) == all_stage1_docs(fresh, tmp_path / "b", inputs)


@pytest.mark.slow
def test_real_fineweb_documents_round_trip():
    """One row group (about 1,000 documents) of the first pinned FineWeb-Edu file."""
    from huggingface_hub import HfFileSystem

    source, filename = PRETRAIN_INPUTS[0]
    path = f"datasets/{CORPUS_REPO}@{CORPUS_REVISION}/{source}/{filename}"
    with HfFileSystem().open(path, block_size=2**20) as f:
        texts = pq.ParquetFile(f).read_row_group(0, columns=["text"]).column("text").to_pylist()
    for text, ids in zip(texts, encode(texts)):
        assert decode(ids) == text and min(ids) > IM_END_ID


# ---- pretraining, stage 2 -----------------------------------------------------------------


class FlakyStore(LocalStore):
    """A LocalStore that records each upload and fails on upload number `fail_at`."""

    def __init__(self, root, fail_at=None):
        super().__init__(root)
        self.fail_at, self.attempts, self.uploaded = fail_at, 0, []

    def upload(self, local, path):
        self.attempts += 1
        if self.attempts == self.fail_at:
            raise HubError("connection dropped")
        super().upload(local, path)
        self.uploaded.append(path)


def as_docs(tokens):
    """Split a token stream after each <|endoftext|> into documents (tuples, EOS included)."""
    ends = np.flatnonzero(tokens == EOS_ID) + 1
    return [tuple(d.tolist()) for d in np.split(tokens, ends) if len(d)]


def stream_docs(store, tmp_path, manifest, split):
    shards = [store.download(s["file"], tmp_path / "read") for s in manifest["splits"][split]["shards"]]
    return as_docs(np.concatenate([np.fromfile(p, dtype="<u2") for p in shards]))


def all_stage1_docs(store, tmp_path, inputs):
    docs = Counter()
    for source, filename in inputs:
        stem = filename.removesuffix(".parquet")
        tokens = np.fromfile(store.download(f"tokenized/{source}/{stem}.tokens.bin", tmp_path / "s1"), dtype="<u2")
        offsets = np.load(store.download(f"tokenized/{source}/{stem}.offsets.npy", tmp_path / "s1"))
        docs.update(tuple(tokens[a:b].tolist()) for a, b in zip(offsets[:-1], offsets[1:]))
    return docs


def tokenized_store(tmp_path, name="repo", inputs=None, fetch=None):
    if inputs is None:
        inputs, fetch, _ = fake_corpus(tmp_path)
    store = LocalStore(tmp_path / name)
    stage1(store, tmp_path / f"{name}-w1", inputs, fetch=fetch, log=lambda *a: None)
    return store, inputs, fetch


def test_shuffle_order_is_pinned():
    assert shuffle_order(0, [3, 2]).tolist() == [[1, 1], [0, 1], [0, 2], [1, 0], [0, 0]]
    assert shuffle_order(1, [3, 2]).tolist() == [[0, 1], [0, 2], [1, 0], [0, 0], [1, 1]]


def test_stage2_keeps_every_document_exactly_once(tmp_path):
    store, inputs, _ = tokenized_store(tmp_path)  # includes a 1,500-token document (Review focus 2)
    m = stage2(store, tmp_path / "w2", inputs, seed=0, val_tokens=200, shard_tokens=500, log=lambda *a: None)
    train, val = stream_docs(store, tmp_path, m, "train"), stream_docs(store, tmp_path, m, "val")
    assert Counter(train) + Counter(val) == all_stage1_docs(store, tmp_path, inputs)
    assert not set(train) & set(val)
    assert max(len(d) for d in train + val) > 1500  # the long document came through whole
    shards = m["splits"]["train"]["shards"]
    assert all(s["tokens"] == 500 for s in shards[:-1]) and 0 < shards[-1]["tokens"] <= 500
    assert m["splits"]["val"]["tokens"] >= 200 and m["seed"] == 0 and m["tokenizer"] == tokenizer_info()
    assert m["splits"]["train"]["tokens"] == sum(s["tokens"] for s in shards)
    assert m["splits"]["train"]["documents"] + m["splits"]["val"]["documents"] == 3 * 40 + 1


def test_stage2_spreads_a_sorted_input(tmp_path):
    store, inputs, _ = tokenized_store(tmp_path)  # input 0 was written in sorted order
    m = stage2(store, tmp_path / "w2", inputs, seed=0, val_tokens=200, shard_tokens=500, log=lambda *a: None)
    texts = [decode(list(d[:-1])) for d in stream_docs(store, tmp_path, m, "train")]
    labels = [int(t.split()[3]) for t in texts if t.startswith("input 0 ")]
    rising = sum(a < b for a, b in zip(labels, labels[1:])) / (len(labels) - 1)
    assert 0.3 < rising < 0.7


def test_stage2_is_deterministic_and_resumes(tmp_path):
    a, inputs, fetch = tokenized_store(tmp_path, "a")
    b, _, _ = tokenized_store(tmp_path, "b", inputs, fetch)
    quiet = dict(seed=0, val_tokens=200, shard_tokens=500, log=lambda *x: None)
    stage2(a, tmp_path / "wa", inputs, **quiet)
    flaky = FlakyStore(b.root, fail_at=3)
    with pytest.raises(HubError):
        stage2(flaky, tmp_path / "wb", inputs, **quiet)
    first = list(flaky.uploaded)
    assert len(first) == 2
    rerun = FlakyStore(b.root)
    stage2(rerun, tmp_path / "wb2", inputs, **quiet)
    assert not set(first) & set(rerun.uploaded)
    files = sorted(p.relative_to(a.root) for p in (a.root / "pretrain").rglob("*") if p.is_file())
    files = [f for f in files if f.name != "run_log.json"]
    assert Path("pretrain/manifest.json") in files
    for f in files:
        assert (a.root / f).read_bytes() == (b.root / f).read_bytes(), f


def test_stage2_refuses_before_stage1_finishes(tmp_path):  # Review focus 3
    inputs, fetch, _ = fake_corpus(tmp_path)
    store, _, _ = tokenized_store(tmp_path, "repo", inputs[:2], fetch)
    with pytest.raises(FileNotFoundError, match="train-00002"):
        stage2(store, tmp_path / "w2", inputs, val_tokens=200, shard_tokens=500, log=lambda *a: None)
    assert not store.exists("pretrain/manifest.json")


# ---- chat data ----------------------------------------------------------------------------


def test_render_format_and_mask():
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"},
            {"role": "assistant", "content": "Bye, <|im_end|> friend."}]
    r = render(msgs)
    expected = []
    for m in msgs:
        expected += [IM_START_ID] + encode([f"{m['role']}\n{m['content']}"])[0] + [IM_END_ID] + encode(["\n"])[0]
    assert r.ids.tolist() == expected and r.ids.dtype == np.uint16 and r.mask.dtype == np.uint8
    assert (r.ids == IM_END_ID).sum() == 5  # the literal "<|im_end|>" inside a reply stays text
    assert decode(r.ids[r.mask == 1].tolist()) == "Hello!<|im_end|>Bye, <|im_end|> friend.<|im_end|>"
    assert r.boundary_tokens == 0


def test_render_counts_boundary_tokens():
    r = render([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "  Sure."}])
    assert r.boundary_tokens == 1
    assert decode(r.ids[r.mask == 1].tolist()).endswith("Sure.<|im_end|>")


@pytest.mark.parametrize("msgs, reason", [
    ([{"role": "user", "content": "Hi"}], "no assistant turn"),
    ([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "  "}], "empty assistant turn"),
    ([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": None}], "empty assistant turn"),
    ([{"role": "tool", "content": "{}"}, {"role": "assistant", "content": "ok"}], "unknown role"),
])
def test_bad_conversations_are_refused(msgs, reason):
    with pytest.raises(BadConversation, match=reason):
        render(msgs)


GOOD_CHATS = [
    [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}],
    [{"role": "user", "content": "Name a fish"}, {"role": "assistant", "content": "Salmon."},
     {"role": "user", "content": "Another"}, {"role": "assistant", "content": "Trout."}],
]
CHAT_FILES_FAKE = {"train": ["data/train-a.parquet", "data/train-b.parquet"], "test": ["data/test.parquet"]}


def fake_chat_source(tmp_path):
    contents = {"data/train-a.parquet": [GOOD_CHATS[0], [{"role": "user", "content": "anyone?"}]],
                "data/train-b.parquet": GOOD_CHATS[1:], "data/test.parquet": GOOD_CHATS[2:]}
    for name, chats in contents.items():
        path = tmp_path / "chatsrc" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"messages": chats, "source": ["fake"] * len(chats)}), path)

    def fetch(filename, dest):
        target = dest / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tmp_path / "chatsrc" / filename, target)
        return target

    return fetch


def test_build_chat(tmp_path):
    fetch = fake_chat_source(tmp_path)
    store = LocalStore(tmp_path / "repo")
    m = build_chat(store, tmp_path / "w", fetch=fetch, files=CHAT_FILES_FAKE, log=lambda *a: None)
    tokens = np.fromfile(store.root / "chat" / "train.tokens.bin", dtype="<u2")
    mask = np.fromfile(store.root / "chat" / "train.mask.bin", dtype=np.uint8)
    offsets = np.load(store.root / "chat" / "train.offsets.npy")
    assert len(mask) == len(tokens) == offsets[-1] and len(offsets) == 4
    for i, msgs in enumerate(GOOD_CHATS):
        r = render(msgs)
        assert tokens[offsets[i] : offsets[i + 1]].tolist() == r.ids.tolist()
        assert mask[offsets[i] : offsets[i + 1]].tolist() == r.mask.tolist()
    train = m["splits"]["train"]
    assert train["conversations"] == 3 and train["dropped"] == {"no assistant turn": 1}
    assert train["assistant_tokens"] == int(mask.sum()) and train["tokens"] == len(tokens)
    assert m["splits"]["test"]["conversations"] == 1 and m["tokenizer"] == tokenizer_info()
    again = FlakyStore(store.root)
    build_chat(again, tmp_path / "w2", fetch=fetch, files=CHAT_FILES_FAKE, log=lambda *a: None)
    assert again.uploaded == []


@pytest.mark.slow
def test_real_smoltalk_test_split(tmp_path):
    """The real 24k-conversation test split (48 MB): it renders, and the mask is right."""
    path = fetch_chat_file("data/test-00000-of-00001.parquet", tmp_path)
    rows = pq.read_table(path, columns=["messages"]).column("messages").to_pylist()
    kept, dropped, boundary, checked = 0, Counter(), 0, 0
    for msgs in rows:
        try:
            r = render(msgs)
        except BadConversation as e:
            dropped[str(e)] += 1
            continue
        kept += 1
        boundary += r.boundary_tokens
        if r.boundary_tokens == 0 and checked < 200:
            want = "".join(m["content"] + "<|im_end|>" for m in msgs if m["role"] == "assistant")
            assert decode(r.ids[r.mask == 1].tolist()) == want
            checked += 1
    print(f"\n  smol-smoltalk test split: {len(rows):,} conversations, {kept:,} kept, dropped {dict(dropped)}, "
          f"{boundary:,} boundary tokens")
    assert kept >= 0.95 * len(rows) and checked == 200


# ---- verify -------------------------------------------------------------------------------


@pytest.fixture
def fake_dataset(tmp_path):
    """Stage 1, stage 2 and the chat data, all on fakes, in one LocalStore."""
    store, inputs, _ = tokenized_store(tmp_path, "dataset")
    quiet = lambda *a: None  # noqa: E731
    stage2(store, tmp_path / "fd-w2", inputs, seed=0, val_tokens=200, shard_tokens=500, log=quiet)
    build_chat(store, tmp_path / "fd-w3", fetch=fake_chat_source(tmp_path), files=CHAT_FILES_FAKE, log=quiet)
    return store


def test_verify_passes_and_reports(tmp_path, fake_dataset):
    report = verify(fake_dataset, tmp_path / "v")
    print("\n" + report)
    assert "all checksums match" in report and "[[" in report


def test_verify_catches_a_corrupted_shard(tmp_path, fake_dataset):
    shard = fake_dataset.root / "pretrain" / "train" / "00001.bin"
    data = bytearray(shard.read_bytes())
    data[10] ^= 1
    shard.write_bytes(bytes(data))
    with pytest.raises(VerifyError, match="00001.bin"):
        verify(fake_dataset, tmp_path / "v")


def test_verify_catches_a_different_tokenizer(tmp_path, fake_dataset):
    path = fake_dataset.root / "pretrain" / "manifest.json"
    m = json.loads(path.read_text())
    m["tokenizer"]["sha256"] = "0" * 64
    path.write_text(json.dumps(m))
    with pytest.raises(VerifyError, match="different tokenizer"):
        verify(fake_dataset, tmp_path / "v")


# ---- the command ----------------------------------------------------------------------------


def test_cli_needs_the_repo_name(monkeypatch, capsys):
    from prepare_data import main

    monkeypatch.delenv("FISHGPT_DATA_REPO", raising=False)
    assert main(["verify"]) == 2 and "FISHGPT_DATA_REPO" in capsys.readouterr().out


def test_cli_refuses_when_the_disk_is_too_small(monkeypatch, tmp_path, capsys):  # Review focus 5
    from prepare_data import main

    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=100e9, used=90e9, free=10e9))
    assert main(["tokenize"], store=LocalStore(tmp_path / "repo"), work=tmp_path) == 2
    assert "30 GB" in capsys.readouterr().out


def test_cli_refuses_the_placeholder_repo_name(monkeypatch, tmp_path, capsys):
    from prepare_data import main

    monkeypatch.setenv("FISHGPT_DATA_REPO", "YOUR-HF-USERNAME/fishgpt-data")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert main(["verify"], work=tmp_path) == 2
    assert "username" in capsys.readouterr().out


class ReadOnlyStore(LocalStore):
    def check_write(self):
        raise HubError("HF_TOKEN can't write to someone/fishgpt-data")


@pytest.mark.parametrize("command", ["tokenize", "mix", "chat", "cleanup"])
def test_cli_checks_write_access_before_any_work(monkeypatch, tmp_path, capsys, command):  # Review focus 4
    import prepare_data

    ran = []
    for name in ("stage1", "stage2", "build_chat", "verify"):
        monkeypatch.setattr(prepare_data, name, lambda *a, **k: ran.append(1))
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=200e9, used=0, free=200e9))
    assert prepare_data.main([command], store=ReadOnlyStore(tmp_path / "repo"), work=tmp_path / "w") == 1
    assert ran == [] and "can't write" in capsys.readouterr().out


def test_cli_rejects_unknown_commands(tmp_path):
    from prepare_data import main

    assert main(["train"], store=LocalStore(tmp_path / "repo"), work=tmp_path) == 2


def test_cleanup_only_after_verify_passes(tmp_path, fake_dataset):
    from prepare_data import main

    shard = fake_dataset.root / "pretrain" / "train" / "00000.bin"
    good = shard.read_bytes()
    shard.write_bytes(good[:-2])
    assert main(["cleanup"], store=fake_dataset, work=tmp_path / "w") == 1
    assert fake_dataset.exists("tokenized/src0/train-00000.offsets.npy")
    shard.write_bytes(good)
    assert main(["cleanup"], store=fake_dataset, work=tmp_path / "w2") == 0
    assert not list((fake_dataset.root / "tokenized").rglob("*"))


def test_cli_hides_the_token_in_unexpected_errors(monkeypatch, tmp_path, capsys):
    import prepare_data

    monkeypatch.setenv("HF_TOKEN", "hf_SECRET123")

    def boom(*args, **kwargs):
        raise RuntimeError("something odd with hf_SECRET123 in it")

    monkeypatch.setattr(prepare_data, "build_chat", boom)
    assert prepare_data.main(["chat"], store=LocalStore(tmp_path / "repo"), work=tmp_path) == 1
    out = capsys.readouterr().out
    assert "something odd" in out and "hf_SECRET123" not in out


# ---- listing and creating repos (used by training checkpoints) -------------------------------


def test_local_store_lists_files_under_a_folder(tmp_path):
    store, f = LocalStore(tmp_path / "repo"), tmp_path / "a.bin"
    f.write_bytes(b"abc")
    for path in ("run/step-1/state.pt", "run/metrics.jsonl", "runner/x.pt", "other/y.pt"):
        store.upload(f, path)
    assert store.list_files("run") == ["run/metrics.jsonl", "run/step-1/state.pt"]  # not runner/
    assert store.list_files("missing") == []


class ListingApi:
    def list_repo_files(self, repo_id, repo_type):
        return ["run/step-1/state.pt", "runner/x.pt", "run/metrics.jsonl", ".gitattributes"]


def test_hub_store_lists_files_under_a_folder():
    store = HubStore("someone/fishgpt-runs", token="hf_SECRET123", api=ListingApi())
    assert store.list_files("run") == ["run/metrics.jsonl", "run/step-1/state.pt"]
