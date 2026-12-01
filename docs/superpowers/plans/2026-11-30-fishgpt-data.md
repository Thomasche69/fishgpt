# fishgpt training data: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the pipeline that turns SmolLM's corpus and smol-smoltalk into shuffled,
verified token files in a private Hugging Face dataset, run on Colab's CPU runtime.

**Architecture:** A `fishgpt/data/` package with one file per job: the tokenizer, a storage
interface (Hugging Face, or a local folder for tests), pretraining stage 1 (one parquet
file → tokens + offsets, resumable), stage 2 (a deterministic shuffle, the train/val split
and 100M-token shards), the chat data with its assistant mask, and `verify`.
`prepare_data.py` is the command the notebook runs.

**Tech stack:** Python 3.12, numpy, pyarrow, `tokenizers` 0.23, `huggingface_hub` 2.5,
pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-fishgpt-data-design.md`. Read it first; this
plan only adds names, signatures and tests.

## Global constraints

- Tokenizer: `HuggingFaceTB/SmolLM2-135M` at revision
  `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. Its vocabulary has 49,152 entries:
  `<|endoftext|>` = 0, `<|im_start|>` = 1, `<|im_end|>` = 2.
- Pretraining text: `HuggingFaceTB/smollm-corpus` at
  `3ba9d605774198c5868892d7a8deda78031a781f`.
  - `fineweb-edu-dedup` files 29, 88, 146, 205 (of 234);
  - `cosmopedia-v2` files 13, 39, 65, 91 (of 104);
  - only the `text` column is used.
- Chat data: `HuggingFaceTB/smol-smoltalk` at `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`.
- Formats:
  - tokens are little-endian `uint16`;
  - offsets are `int64`, one more entry than there are documents or conversations;
  - the chat mask is `uint8`.
- Shuffle seed 0. Validation is about 10M tokens. Shards are 100M tokens each.
- Text is always encoded with special tokens treated as plain text. Only the separators and
  chat markers this pipeline adds become IDs 0, 1 and 2.
- No GPU anywhere.
- `HF_TOKEN` comes from the environment only. It never goes in argv, never in output, and
  never in an exception message or its chain.
- Manifests are byte-identical on a rerun. Timings and dates go in `run_log.json`.
- On the Mac, tests use tiny fake inputs in `tmp_path`. Never download a full corpus file
  on the Mac (32 GB of free disk).
- Layout of the Hugging Face repo:
  - `tokenized/<source>/<stem>.tokens.bin` and `.offsets.npy`;
  - `pretrain/{train,val}/NNNNN.bin`, `pretrain/manifest.json`, `pretrain/run_log.json`;
  - `chat/{train,test}.{tokens.bin,mask.bin,offsets.npy}`, `chat/manifest.json`,
    `chat/run_log.json`.
- Run tests with `.venv/bin/python -m pytest`. The `slow` tests need network access and are
  run too.

## Review focus

1. A document whose `text` is empty or missing must be skipped and counted, not crash the
   run or produce an empty document. *Test in Task 3.*
2. A document longer than a whole shard must still come out exactly once, split across
   shards. *Test in Task 4.*
3. Running `mix` before `tokenize` has finished must stop with a message naming the missing
   inputs, not write a partial dataset. *Test in Task 4.*
4. A token that's missing, rejected or lacks write access must give a plain explanation
   without showing the token. *Test in Task 2.*
5. Starting `tokenize` or `mix` on a runtime with too little disk must refuse up front, not
   fail hours in. *Test in Task 7.*

---

### Task 1: Tokenizer, vocabulary and housekeeping

**Files:**
- Create: `fishgpt/data/__init__.py` (empty), `fishgpt/data/tokenizer.py`,
  `tests/test_data.py`
- Modify:
  - `.gitignore`: `data/` → `/data/`;
  - `requirements.txt`: add `tokenizers` and `pyarrow`;
  - `pyproject.toml`: the `slow` marker text becomes "needs Qwen's weights, downloads from
    Hugging Face, or runs for minutes";
  - `fishgpt/config.py:88`: the default of `scaled()` goes from `vocab_size: int = 50304`
    to `49152`; update the `fish_s` docstring;
  - `fishgpt/model.py:117`: the docstring's "50,304 entries" → "49,152 entries";
  - `tests/test_model.py:218`: "ln(50304) = 10.83" → "ln(49152) = 10.80".

**Interfaces (produces):**
```python
TOKENIZER_REPO = "HuggingFaceTB/SmolLM2-135M"
TOKENIZER_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
VOCAB_SIZE = 49152
EOS_ID, IM_START_ID, IM_END_ID = 0, 1, 2
def load_tokenizer() -> tokenizers.Tokenizer          # cached; encode_special_tokens = True
def tokenizer_info() -> dict                          # {"repo", "revision", "sha256"}
def encode(texts: list[str]) -> list[list[int]]       # plain text, add_special_tokens=False
def decode(ids: list[int]) -> str                     # skip_special_tokens=False
```

- [ ] **Step 1: Write the failing tests** in `tests/test_data.py`:

```python
TRICKY = [
    "Grüße aus Köln — 你好，世界 🐟🐠",
    "tabs\tand   spaces\n\n\n  trailing  ",
    "quotes <|endoftext|> and <|im_start|>user<|im_end|>",
    "x" * 5000,
]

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
```

- [ ] **Step 2: Run them to see them fail.**
  `.venv/bin/python -m pytest tests/test_data.py -v`. Expected: an ImportError for
  `fishgpt.data.tokenizer`.
- [ ] **Step 3: Implement `fishgpt/data/tokenizer.py`.**
  - Download `tokenizer.json` with `hf_hub_download` at the pinned revision.
  - Load it with `tokenizers.Tokenizer.from_file` and set `encode_special_tokens = True`.
  - Raise `ValueError` if the size or the three IDs differ.
  - `sha256` is the hash of the `tokenizer.json` file.
  - Make the config, docstring, `.gitignore`, requirements and marker edits listed above.
- [ ] **Step 4: Run the tests.** `.venv/bin/python -m pytest tests/test_data.py
  tests/test_model.py -v`. Expected: all pass.
- [ ] **Step 5: Check that git now sees the package.**
  `git check-ignore -v fishgpt/data/tokenizer.py` should print nothing (exit code 1).
- [ ] **Step 6: Commit.** Message: "Load SmolLM's tokenizer and use its 49,152-entry
  vocabulary".

### Task 2: Storage: Hugging Face, or a local folder for tests

**Files:** Create `fishgpt/data/hub.py`. Tests go in `tests/test_data.py`.

**Interfaces (produces):**
```python
class HubError(RuntimeError): ...
class Store(Protocol):
    def exists(self, path: str) -> bool
    def size(self, path: str) -> int | None
    def upload(self, local: Path, path: str) -> None
    def download(self, path: str, dest: Path) -> Path   # returns dest / path
    def delete_folder(self, prefix: str) -> None        # gone from history too
class LocalStore:                                       # implements Store
    def __init__(self, root: Path)                      # keeps .root (tests edit files there)
class HubStore:                                         # implements Store, dataset repos
    def __init__(self, repo_id: str, token: str | None = None, api: HfApi | None = None)
def redact(text: str, secret: str | None) -> str
```

`HubStore`:
- **Token:** it reads `HF_TOKEN` from the environment when `token` is None. With no token
  at all it raises `HubError("HF_TOKEN is not set: add it in Colab's Secrets panel and run
  the setup cell")`.
- **Methods:** each wraps one `HfApi` call, always with `repo_type="dataset"`:
  - `file_exists`;
  - `get_paths_info` (its `.size`);
  - `upload_file`;
  - `hf_hub_download(local_dir=dest)`;
  - `delete_folder`, followed by `permanently_delete_lfs_files` on the
    `list_lfs_files(...)` entries whose `filename` starts with `prefix + "/"`.
- **Errors:** every call catches `Exception`. It re-raises `HubError(explanation + ": " +
  redact(str(e), token)) from None`. The explanation depends on the HTTP status found at
  `e.response.status_code`:
  - 401 → "Hugging Face doesn't accept HF_TOKEN (deleted, expired or mistyped)";
  - 403 → "HF_TOKEN can't write to {repo_id}: give the fine-grained token read and write
    access to that repo";
  - 404 → "{repo_id} not found, or not visible to this token";
  - otherwise "Hugging Face request failed".

- [ ] **Step 1: Write the failing tests:**

```python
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
    def __init__(self, status): self.status = status
    def __getattr__(self, name):
        def fail(*args, **kwargs): raise FakeHTTPError(self.status)
        return fail

@pytest.mark.parametrize("status, words", [(401, "doesn't accept"), (403, "can't write"), (404, "not found")])
def test_hub_errors_explain_and_hide_the_token(tmp_path, status, words):
    f = tmp_path / "a.bin"; f.write_bytes(b"abc")
    store = HubStore("someone/fishgpt-data", token="hf_SECRET123", api=FailingApi(status))
    with pytest.raises(HubError) as e:
        store.upload(f, "x/a.bin")
    assert words in str(e.value) and "hf_SECRET123" not in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__

def test_hub_store_needs_a_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(HubError, match="HF_TOKEN is not set"):
        HubStore("someone/fishgpt-data")
```

- [ ] **Step 2: Run them to see them fail.** `.venv/bin/python -m pytest tests/test_data.py -k
  "store or hub" -v`. Expected: an ImportError.
- [ ] **Step 3: Implement `fishgpt/data/hub.py`** as specified above. `LocalStore` copies
  files with `shutil.copyfile`, creating parent folders as needed.
- [ ] **Step 4: Run them to see them pass.** Same command. Expected: all pass.
- [ ] **Step 5: Commit.** Message: "Add storage on Hugging Face, with a local stand-in for
  tests".

### Task 3: Stage 1: tokenize each input file

**Files:** Create `fishgpt/data/pretrain.py`. Tests go in `tests/test_data.py`.

**Interfaces:**
- Consumes `encode`, `decode`, `EOS_ID`, `tokenizer_info` (Task 1) and `Store`,
  `LocalStore` (Task 2).
- Produces:
```python
CORPUS_REPO = "HuggingFaceTB/smollm-corpus"
CORPUS_REVISION = "3ba9d605774198c5868892d7a8deda78031a781f"
PRETRAIN_INPUTS: list[tuple[str, str]]   # (source, filename): fineweb 29, 88, 146, 205, then cosmopedia 13, 39, 65, 91
# e.g. ("fineweb-edu-dedup", "train-00029-of-00234.parquet"), ("cosmopedia-v2", "train-00013-of-00104.parquet")
def fetch_corpus_file(source: str, filename: str, dest: Path) -> Path
def tokenize_parquet(parquet: Path, out_dir: Path, name: str) -> tuple[Path, Path, dict]
    # -> (<name>.tokens.bin, <name>.offsets.npy, {"documents", "tokens", "skipped_empty"})
def stage1(store: Store, work: Path, inputs=PRETRAIN_INPUTS, fetch=fetch_corpus_file, log=print) -> None
```
- In the repo, stage 1 writes `tokenized/{source}/{stem}.tokens.bin` and then
  `tokenized/{source}/{stem}.offsets.npy`, where `stem` is the filename without
  `.parquet`.
- An input is done when its offsets file exists in the store.
- `tokenize_parquet` reads the `text` column one row group at a time, writes to temporary
  names and renames them when complete.
- `stage1` deletes each parquet file after use.

- [ ] **Step 1: Write the failing tests.** Add a helper `write_parquet(path, texts)` that
  calls `pq.write_table(pa.table({"text": texts}), path, row_group_size=3)`. Add a helper
  `fake_corpus(tmp_path, n_inputs=3, docs=40, sorted_input=0, long_doc_input=2)`. It writes
  parquet files under `tmp_path / "corpus" / source / filename`, where:
  - `source` is `f"src{i % 2}"` and the filename is `f"train-{i:05d}.parquet"`;
  - documents read `f"input {i} document {j:03d} " + "word " * (j % 7)`;
  - the input `sorted_input` is written in sorted order;
  - the input `long_doc_input` gets one extra document of `"long " * 1500`.

  It returns `(inputs, fetch, calls)`, where `fetch` copies a file into
  `dest / source / filename` and appends the filename to `calls`.

```python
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
        doc = tokens[offsets[i]:offsets[i + 1]]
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

@pytest.mark.slow
def test_real_fineweb_documents_round_trip():
    """One row group (about 1,000 documents) of the first pinned FineWeb-Edu file."""
    source, filename = PRETRAIN_INPUTS[0]
    path = f"datasets/{CORPUS_REPO}@{CORPUS_REVISION}/{source}/{filename}"
    with HfFileSystem().open(path, block_size=2**20) as f:
        texts = pq.ParquetFile(f).read_row_group(0, columns=["text"]).column("text").to_pylist()
    for text, ids in zip(texts, encode(texts)):
        assert decode(ids) == text and min(ids) > IM_END_ID
```

- [ ] **Step 2: Run them to see them fail.** `.venv/bin/python -m pytest tests/test_data.py -k
  "tokenize_parquet or stage1 or real_fineweb" -v`. Expected: an ImportError.
- [ ] **Step 3: Implement `tokenize_parquet`, `stage1` and `fetch_corpus_file`.**
  - `fetch_corpus_file` calls `hf_hub_download(CORPUS_REPO, f"{source}/{filename}",
    repo_type="dataset", revision=CORPUS_REVISION, local_dir=dest)`.
  - `stage1` logs each input's documents, tokens and seconds.
- [ ] **Step 4: Run them to see them pass.** Same command. Expected: all pass.
- [ ] **Step 5: Commit.** Message: "Tokenize corpus files one at a time, resumably".

### Task 4: Stage 2: shuffle, split, shard

**Files:** Modify `fishgpt/data/pretrain.py`. Tests go in `tests/test_data.py`.

**Interfaces:**
- Consumes the Task 3 layout of `tokenized/` and `Store`.
- Produces:
```python
SEED, VAL_TOKENS, SHARD_TOKENS = 0, 10_000_000, 100_000_000
def shuffle_order(seed: int, docs_per_input: list[int]) -> np.ndarray   # (n, 2) int64: (input, doc)
def stage2(store: Store, work: Path, inputs=PRETRAIN_INPUTS, seed=SEED,
           val_tokens=VAL_TOKENS, shard_tokens=SHARD_TOKENS, log=print) -> dict   # the manifest
```

**The shuffle** must not depend on numpy's random generator. Use this algorithm, which the
pinned test fixes:
```python
def _splitmix64(x):  # x: uint64 array; wraps on overflow
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))
# key = _splitmix64((seed << 48) | (input << 32) | doc), all uint64
# order = np.argsort(key, kind="stable")
```

**Stage 2:**
1. If any input's offsets file is missing from the store, raise `FileNotFoundError` naming
   every missing input.
2. Download and memory-map each input.
3. The validation set is the shortest prefix of the order with at least `val_tokens`
   tokens. Training is the rest.
4. Write the documents in order into `NNNNN.bin` shards of exactly `shard_tokens` tokens;
   only the last shard can be shorter. Documents continue across shard boundaries.
5. Upload each shard unless the store already has it at the same size.
6. Upload `pretrain/manifest.json` last. Write it with `json.dumps(..., indent=2,
   sort_keys=True)` and these keys:
   - `format` = "fishgpt-pretrain-v1"; `dtype` = "uint16"; `eos_id`; `seed`;
   - `tokenizer` = `tokenizer_info()`;
   - `source` = {`repo`, `revision`, `files`: ["fineweb-edu-dedup/train-00029-of-00234.parquet", …]};
   - `git_commit` = `git rev-parse HEAD`, or "unknown" when git isn't available;
   - `splits.{train,val}`: `documents`, `tokens`, `tokens_per_source`, and `shards`: a list
     of {`file`, `tokens`, `sha256`, `tokens_per_source`}.
7. Append `{"command": "mix", "seconds", "finished_utc"}` to `pretrain/run_log.json`.

- [ ] **Step 1: Write the failing tests.** Add a helper
  `stream_docs(store, tmp_path, manifest, split) -> list[tuple[int, ...]]`. It downloads the
  split's shards in manifest order, concatenates them, and splits the stream after each
  `EOS_ID`. Add a helper `all_stage1_docs(store, tmp_path, inputs) -> Counter` that reads
  every `tokenized/` input and returns its documents as token tuples, each ending in
  `EOS_ID`. Add a helper `FlakyStore(LocalStore)` that records each uploaded path in
  `.uploaded` and raises `HubError` on upload number `fail_at`.

```python
def test_shuffle_order_is_pinned():
    assert shuffle_order(0, [3, 2]).tolist() == [[1, 1], [0, 1], [0, 2], [1, 0], [0, 0]]
    assert shuffle_order(1, [3, 2]).tolist() == [[0, 1], [0, 2], [1, 0], [0, 0], [1, 1]]

def test_stage2_keeps_every_document_exactly_once(tmp_path):
    store = LocalStore(tmp_path / "repo")
    inputs, fetch, _ = fake_corpus(tmp_path)  # includes a 1,500-token document (Review focus 2)
    stage1(store, tmp_path / "w1", inputs, fetch=fetch)
    m = stage2(store, tmp_path / "w2", inputs, seed=0, val_tokens=200, shard_tokens=500)
    train, val = stream_docs(store, tmp_path, m, "train"), stream_docs(store, tmp_path, m, "val")
    assert Counter(train) + Counter(val) == all_stage1_docs(store, tmp_path, inputs)
    assert not set(train) & set(val)
    shards = m["splits"]["train"]["shards"]
    assert all(s["tokens"] == 500 for s in shards[:-1]) and 0 < shards[-1]["tokens"] <= 500
    assert m["splits"]["val"]["tokens"] >= 200 and m["seed"] == 0 and m["tokenizer"] == tokenizer_info()

def test_stage2_spreads_a_sorted_input(tmp_path):
    ...  # same setup; input 0 was written sorted
    labels = [int(decode(list(d[:-1])).split()[3]) for d in train if decode(list(d[:-1])).startswith("input 0 ")]
    rising = sum(a < b for a, b in zip(labels, labels[1:])) / (len(labels) - 1)
    assert 0.3 < rising < 0.7

def test_stage2_is_deterministic_and_resumes(tmp_path):
    # Stage 1 into two folders, A and B (plain LocalStores).
    # Run stage2 on A cleanly.
    # Run stage2 on FlakyStore(B's root, fail_at=3): it raises HubError after 2 uploads.
    # Rerun stage2 on FlakyStore(B's root, fail_at=None), fresh work dir, and check:
    #   - none of the 2 paths uploaded by the failed run is uploaded again;
    #   - every file under pretrain/ except run_log.json is byte-identical in A and B,
    #     manifest included.
    ...

def test_stage2_refuses_before_stage1_finishes(tmp_path):  # Review focus 3
    store = LocalStore(tmp_path / "repo")
    inputs, fetch, _ = fake_corpus(tmp_path)
    stage1(store, tmp_path / "w1", inputs[:2], fetch=fetch)
    with pytest.raises(FileNotFoundError, match="train-00002"):
        stage2(store, tmp_path / "w2", inputs, val_tokens=200, shard_tokens=500)
    assert not store.exists("pretrain/manifest.json")
```

- [ ] **Step 2: Run them to see them fail.** `.venv/bin/python -m pytest tests/test_data.py -k
  "shuffle or stage2" -v`. Expected: an ImportError for `shuffle_order`.
- [ ] **Step 3: Implement `shuffle_order` and `stage2`** as specified. Use memory maps, and
  never hold a whole input in memory. Only the doc index arrays live in memory.
- [ ] **Step 4: Run them to see them pass.** Same command. Expected: all pass.
- [ ] **Step 5: Commit.** Message: "Shuffle, split and shard the pretraining tokens
  deterministically".

### Task 5: Chat data

**Files:** Create `fishgpt/data/chat.py`. Tests go in `tests/test_data.py`.

**Interfaces:**
- Consumes `load_tokenizer`, `encode`, the special IDs and `tokenizer_info` (Task 1), and
  `Store` (Task 2).
- Produces:
```python
CHAT_REPO = "HuggingFaceTB/smol-smoltalk"
CHAT_REVISION = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
CHAT_FILES = {"train": [f"data/train-0000{i}-of-00004.parquet" for i in range(4)],
              "test": ["data/test-00000-of-00001.parquet"]}
class BadConversation(ValueError): ...          # message is the reason
@dataclass
class Rendered:
    ids: np.ndarray        # uint16
    mask: np.ndarray       # uint8, 1 = trained on
    boundary_tokens: int
def render(messages: list[dict]) -> Rendered
def fetch_chat_file(filename: str, dest: Path) -> Path
def build_chat(store: Store, work: Path, fetch=fetch_chat_file, files=CHAT_FILES, log=print) -> dict
```

**Rendering:** each message becomes `[IM_START_ID] + encode([f"{role}\n{content}"])[0] +
[IM_END_ID] + encode(["\n"])[0]`.

**The reasons, in the order they are checked:**
1. a role other than system, user or assistant → "unknown role";
2. no assistant message → "no assistant turn";
3. an assistant message whose content is None or only whitespace → "empty assistant turn".

**The mask rule (this settles the spec's open boundary choice):**
- Encode the header `f"{role}\n"` alone, then the whole piece.
- If the piece's token IDs start with the header's, every token after the header is content.
- Otherwise, the first token where they differ spans header and content (this happens
  when content starts with whitespace, e.g. "  Sure" → "\n " merges). That token is
  unmasked and adds 1 to `boundary_tokens`, and content starts at the next token.
- The mask is 1 on the content tokens of assistant messages and on their `IM_END_ID`, and 0
  everywhere else.

**`build_chat`:**
- Processes each split's files in order. Conversations that fail are dropped and counted
  by reason.
- Writes and uploads `chat/{split}.tokens.bin`, `.mask.bin` and `.offsets.npy`, then
  `chat/manifest.json` last (sorted keys). The manifest holds:
  - `format` = "fishgpt-chat-v1", `tokenizer`, `source` {repo, revision, files};
  - per split: `conversations`, `tokens`, `assistant_tokens`, `boundary_tokens`,
    `dropped` {reason: count}, and `files` [{file, sha256}].
- If `chat/manifest.json` already exists, it does nothing. Otherwise it rebuilds
  everything; that takes minutes.
- Appends the timing to `chat/run_log.json`.

- [ ] **Step 1: Write the failing tests:**

```python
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

def test_build_chat(tmp_path):
    # Fake parquet files with columns "messages" (list of {role, content}) and "source":
    #   files = {"train": ["data/train-a.parquet", "data/train-b.parquet"], "test": ["data/test.parquet"]};
    #   one training conversation has no assistant turn.
    # Run build_chat into a LocalStore, then check:
    #   len(mask) == len(tokens) == offsets[-1];
    #   every slice tokens[offsets[i]:offsets[i+1]] equals render(...).ids of the i-th kept conversation;
    #   manifest["splits"]["train"]["dropped"] == {"no assistant turn": 1};
    #   manifest["splits"]["train"]["assistant_tokens"] == mask.sum();
    #   a second build_chat call uploads nothing.
    ...

@pytest.mark.slow
def test_real_smoltalk_test_split(tmp_path):
    """The real 24k-conversation test split (48 MB): it renders, and the mask is right."""
    path = fetch_chat_file("data/test-00000-of-00001.parquet", tmp_path)
    # Render every row. Print the counts: kept, dropped by reason, boundary tokens.
    # Assert at least 95% render.
    # For the first 200 kept conversations with boundary_tokens == 0, assert the masked
    # tokens decode to "".join(m["content"] + "<|im_end|>" for each assistant message).
    ...
```

- [ ] **Step 2: Run them to see them fail.** `.venv/bin/python -m pytest tests/test_data.py -k
  "render or bad_conversations or build_chat or smoltalk" -v`. Expected: an ImportError.
- [ ] **Step 3: Implement `fishgpt/data/chat.py`** as specified.
  `fetch_chat_file` uses `hf_hub_download(CHAT_REPO, filename, repo_type="dataset",
  revision=CHAT_REVISION, local_dir=dest)`.
- [ ] **Step 4: Run them to see them pass.** Same command. Expected: all pass. Copy the
  printed real-data counts into the task report.
- [ ] **Step 5: Commit.** Message: "Render smol-smoltalk conversations with an assistant-only
  mask".

### Task 6: Verify

**Files:** Create `fishgpt/data/shards.py`. Tests go in `tests/test_data.py`.

**Interfaces:**
- Consumes the manifests from Tasks 4 and 5, `Store`, `tokenizer_info`, `decode` and
  `VOCAB_SIZE`.
- Produces:
```python
class VerifyError(RuntimeError): ...
def read_tokens(path: Path, dtype=np.uint16) -> np.memmap
def verify(store: Store, work: Path, samples: int = 3) -> str   # the report; raises VerifyError
```

**What `verify` checks**, raising on the first failure with a message that names the
file:
- both manifests are present;
- the manifests' tokenizer SHA-256 equals `tokenizer_info()["sha256"]`. Otherwise:
  "data was made with a different tokenizer";
- every listed file: its size matches its token count, its SHA-256 matches, and every ID is
  below `VOCAB_SIZE`;
- per pretraining split, the `EOS_ID` count equals `documents`;
- per chat split, `offsets[-1]` equals the number of tokens and the mask length equals the
  number of tokens.

**What the report contains:**
- the line "all checksums match";
- tokens per source for train and val;
- the smallest and largest share of each source across the training shards;
- the chat counts, drops and boundary tokens;
- `samples` decoded 200-token windows each from train and val, chosen with a fixed seed;
- `samples` chat conversations with the masked parts wrapped in `[[` `]]`.

- [ ] **Step 1: Write the failing tests.** Add a fixture `fake_dataset(tmp_path)` that runs
  stage 1, stage 2 (`val_tokens=200, shard_tokens=500`) and `build_chat` on fakes into a
  `LocalStore`, and returns the store.

```python
def test_verify_passes_and_reports(tmp_path, fake_dataset):
    report = verify(fake_dataset, tmp_path / "v")
    assert "all checksums match" in report and "[[" in report

def test_verify_catches_a_corrupted_shard(tmp_path, fake_dataset):
    shard = fake_dataset.root / "pretrain" / "train" / "00001.bin"
    data = bytearray(shard.read_bytes()); data[10] ^= 1; shard.write_bytes(bytes(data))
    with pytest.raises(VerifyError, match="00001.bin"):
        verify(fake_dataset, tmp_path / "v")

def test_verify_catches_a_different_tokenizer(tmp_path, fake_dataset):
    path = fake_dataset.root / "pretrain" / "manifest.json"
    m = json.loads(path.read_text()); m["tokenizer"]["sha256"] = "0" * 64; path.write_text(json.dumps(m))
    with pytest.raises(VerifyError, match="different tokenizer"):
        verify(fake_dataset, tmp_path / "v")
```

- [ ] **Step 2: Run them to see them fail.** `.venv/bin/python -m pytest tests/test_data.py -k
  verify -v`. Expected: an ImportError.
- [ ] **Step 3: Implement `fishgpt/data/shards.py`.** Count with numpy over memory maps,
  one shard at a time.
- [ ] **Step 4: Run them to see them pass.** Same command. Expected: all pass.
- [ ] **Step 5: Commit.** Message: "Verify the prepared data and show samples".

### Task 7: The command, the notebook, cleanup

**Files:**
- Create `prepare_data.py` (top level).
- Modify `colab.ipynb`: append cells after the last one, editing the JSON with a short
  script that only adds cells.
- Modify `README.md`: one short "Preparing the data" paragraph.
- Tests go in `tests/test_data.py`.

**Interfaces:**
- Consumes `stage1`, `stage2`, `build_chat`, `verify`, `HubStore` and `Store`.
- Produces:
```python
MIN_FREE_GB = 30
def main(argv: list[str], store: Store | None = None, work: Path | None = None) -> int
```

**Commands:** `tokenize | mix | chat | verify | cleanup`.
- The store defaults to `HubStore(os.environ["FISHGPT_DATA_REPO"])`. If the variable is
  missing, print "Set FISHGPT_DATA_REPO (the setup cell does this)" and return 2.
- `work` defaults to `/content/work` when `/content` exists, and `data/work` otherwise.
- `tokenize` and `mix` first check `shutil.disk_usage(work).free`. Below `MIN_FREE_GB` GB
  they print a message containing "30 GB" and return 2.
- `cleanup` runs `verify` first. Only if it passes does it call
  `store.delete_folder("tokenized")`.
- On any `HubError`, `VerifyError` or `FileNotFoundError`, print it and return 1. No
  traceback, so nothing else can leak.

**Notebook:**
1. A markdown cell, "Prepare the data (CPU runtime, no GPU)". It covers:
   - the setup: a private dataset repo `fishgpt-data`; a fine-grained token with read and
     write access to that repo only, saved in Secrets as `HF_TOKEN`; never pasted anywhere;
   - the order: tokenize (hours, resumable: just rerun the cell) → mix → chat →
     disconnect and start a fresh runtime → verify → cleanup.
2. A setup cell:
   ```python
   os.environ["FISHGPT_DATA_REPO"] = "YOUR-HF-USERNAME/fishgpt-data"
   from google.colab import userdata
   os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
   ```
   It prints only the repo name.
3. One cell per command: `!python -u prepare_data.py tokenize`, and so on.

- [ ] **Step 1: Write the failing tests:**

```python
def test_cli_needs_the_repo_name(monkeypatch, capsys):
    monkeypatch.delenv("FISHGPT_DATA_REPO", raising=False)
    assert main(["verify"]) == 2 and "FISHGPT_DATA_REPO" in capsys.readouterr().out

def test_cli_refuses_when_the_disk_is_too_small(monkeypatch, tmp_path, capsys):  # Review focus 5
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=100e9, used=90e9, free=10e9))
    assert main(["tokenize"], store=LocalStore(tmp_path / "repo"), work=tmp_path) == 2
    assert "30 GB" in capsys.readouterr().out

def test_cli_rejects_unknown_commands(tmp_path):
    assert main(["train"], store=LocalStore(tmp_path / "repo"), work=tmp_path) == 2

def test_cleanup_only_after_verify_passes(tmp_path, fake_dataset):
    shard = fake_dataset.root / "pretrain" / "train" / "00000.bin"
    good = shard.read_bytes(); shard.write_bytes(good[:-2])
    assert main(["cleanup"], store=fake_dataset, work=tmp_path / "w") == 1
    assert fake_dataset.exists("tokenized/src0/train-00000.offsets.npy")
    shard.write_bytes(good)
    assert main(["cleanup"], store=fake_dataset, work=tmp_path / "w2") == 0
    assert not list((fake_dataset.root / "tokenized").rglob("*"))
```

- [ ] **Step 2: Run them to see them fail.** `.venv/bin/python -m pytest tests/test_data.py -k
  "cli or cleanup" -v`. Expected: an ImportError for `prepare_data`.
- [ ] **Step 3: Implement `prepare_data.py`, then the notebook cells and the README
  paragraph.**
- [ ] **Step 4: Run the whole suite.** `.venv/bin/python -m pytest -q`. Expected: everything
  passes, the earlier 37 tests included.
- [ ] **Step 5: Check the notebook.** `python3 -c "import json;
  nb=json.load(open('colab.ipynb')); print(len(nb['cells']))"` should print 7 plus the
  number of cells added. Confirm the earlier cells are unchanged (`git diff colab.ipynb`
  shows additions only).
- [ ] **Step 6: Commit and push** (Colab gets the code through `git pull`). Message: "Add
  prepare_data.py and the notebook cells to prepare the data on Colab".

### Task 8: The real run (the owner on Colab, with Claude)

Not a coding task. Claude walks the owner through it, and no GPU is involved.

1. On the CPU runtime: run the clone cell (pull), the install cell, and the setup cell with
   the owner's repo name.
2. Run `tokenize`. It takes hours, and rerunning the cell resumes it. Then run `mix`, then
   `chat`.
3. Disconnect and delete the runtime, start a fresh one, run clone, install and setup, then
   `verify`. The owner sends Claude the report.
4. If the report looks right, run `cleanup`.
5. Claude adds a "What the run found" section to the design doc with:
   - token counts per source;
   - the range of shares across shards;
   - the chat counts, drops and boundary tokens;
   - the time each stage took;
   - anything that surprised us.

   Then commit and push.
