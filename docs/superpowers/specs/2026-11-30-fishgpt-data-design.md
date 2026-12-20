# fishgpt training data: design

Date: 2026-11-30. Status: approved by the owner on 2026-11-30.

## Why

The owner wants fishgpt to hold a **basic conversation**, and nothing more for now ("I just
want to achieve basic conversation, that's it"). That takes two stages of training:
pretraining on ordinary text, so the model learns language, then a short chat stage on
conversations, so it learns to take turns. This design covers **everything before
training**: the tokenizer, the text for both stages, turning that text into token files,
and where those files live. The training loop is the next design.

The owner chose to start with data collection and preprocessing. They have **1,000 Colab
compute units** in total, for `fish_s` now and `fish_m` later. None of this design needs a
GPU.

## Goals

1. **Pretraining data:** about 5 billion tokens of web text and synthetic textbooks and
   stories. The documents are shuffled, split into training and validation sets, and
   stored as token files that training can read in order and resume from exactly.
2. **Chat data:** all of smol-smoltalk in the chat format the tokenizer already knows. Each
   token carries a mark saying whether the model is trained to produce it (assistant turns
   only).
3. Both live in a **private Hugging Face dataset**. A GPU session can download them in a
   minute or two.
4. Everything runs on **Colab's CPU runtime**. It picks up where it stopped after a
   disconnect, and it is checked on the Mac by tests first.

## Non-goals

- The training loop, the data loader, batch sizes, context length, Muon/AdamW, the
  schedule and checkpoints. All of these belong to the next design.
- Math and code data. Basic conversation is the goal. (smol-smoltalk contains some coding
  conversations; it is used as it is, see below.)
- Extra filtering or deduplication beyond what Hugging Face already did for these
  datasets.
- Training our own tokenizer.
- Preference training (DPO) data.

## Anti-goals (things that would make this a failure even if it ran)

- Using GPU time for any of it.
- The Hugging Face token showing up in any output, error message, notebook cell or file.
- Training data in a sorted order. FineWeb-Edu's files are sorted by crawl date and then
  alphabetically by web address (seen in the files: one file runs 2013 → 2016 → 2018,
  with each crawl's pages in address order). Shuffling must happen at the level of
  documents across all files, not just by concatenating files.
- Any validation document also appearing in training.
- Data tokenized with a different tokenizer than the model will use, without anything
  noticing.
- Losing hours of work to a disconnect.

## Constraints

- **Colab CPU runtime:** few cores and a disk that is wiped on disconnect. Pro+ keeps
  running in the background, but sessions have still dropped before. It costs a small
  fraction of a compute unit per hour.
- **Mac:** 32 GB of free disk (97% full), so the full data is never prepared or stored
  there. The tests use tiny fake inputs.
- **Hugging Face free account:** 100 GB of private storage. This design uses about 11 GB
  at the end (and about 21 GB at the peak, see stage 1).
- **Pinned versions** (looked up on 2026-11-30):
  - tokenizer: `HuggingFaceTB/SmolLM2-135M` at `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`;
  - pretraining text: `HuggingFaceTB/smollm-corpus` at
    `3ba9d605774198c5868892d7a8deda78031a781f`;
  - chat data: `HuggingFaceTB/smol-smoltalk` at `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`.

## Approaches considered

1. **Tokenizer.**
   - **SmolLM's tokenizer** (the owner's choice; they used it for their previous model).
     It has 49,152 entries and was trained on the same corpus we use. It already contains
     the chat markers `<|im_start|>` and `<|im_end|>` (IDs 1 and 2) and `<|endoftext|>`
     (ID 0). It splits numbers into single digits. Every ID fits in 2 bytes. SmolLM and
     SmolLM2 use the identical vocabulary (checked).
   - **Train our own.** Rejected: it would teach how tokenizers are trained, but the
     owner already knows this one.
   - **GPT-2's** (the current placeholder). Rejected: it has no chat markers and handles
     numbers inconsistently.
   - **Qwen's 248k.** Rejected: its embedding table alone would be twice the rest of
     `fish_s`.
2. **Where the data is prepared and stored.**
   - **Colab CPU runtime, stored on Hugging Face as a private dataset** (the owner's
     choice). Downloading from Hugging Face is fast, so GPU sessions start quickly, and
     there's room for `fish_m`'s data later.
   - **Same, stored on Google Drive.** No new account, but reading from Drive in Colab is
     slower and less reliable, and every GPU session pays for that wait.
   - **Prepared on the Mac.** It has 14 fast cores, but it would move 10–20 GB over the
     home connection and fill a nearly full disk.

## Design

Choices marked *(Claude's call)* were not discussed with the owner and can be changed.

### Tokenizer

- `fishgpt/data/tokenizer.py` loads `tokenizer.json` from SmolLM2-135M at the pinned
  revision, using the `tokenizers` library (not transformers).
- It checks: 49,152 entries; `<|endoftext|>` = 0, `<|im_start|>` = 1, `<|im_end|>` = 2.
- It exposes those IDs as constants, plus the SHA-256 of the tokenizer file. Every manifest
  records that hash, so a mismatch between the data and the model's tokenizer is caught.
- **Text is always encoded as plain text.** By default the `tokenizers` library turns the
  literal string `<|endoftext|>` inside a web page into ID 0 (checked: "quotes
  `<|endoftext|>`" encodes to `… 216, 0, …`). That would create a fake document break, or a
  fake end of turn inside a chat. Documents and message contents are therefore encoded with
  special tokens treated as ordinary text (`encode_special_tokens = True`, which decodes
  back exactly). Only the separators and chat markers this design adds become special IDs.
- `scaled()` in `fishgpt/config.py` changes its default vocabulary from 50,304 to
  **49,152**, which is a multiple of 128 and therefore fine for GPU matrix sizes. This
  changes the `fish_s` and `fish_m` parameter counts slightly; the builder reports the new
  ones. `qwen35_08b` is unchanged.

### Pretraining text *(Claude's call: sources, amounts, mix)*

From `HuggingFaceTB/smollm-corpus`:

| source | what it is | files used | tokens (approx.) |
|---|---|---|---|
| `fineweb-edu-dedup` | educational web pages (234 files, ~940M tokens each, sorted by crawl date) | 4, evenly spread: 29, 88, 146, 205 | ~3.8B |
| `cosmopedia-v2` | synthetic textbooks, blog posts and stories (104 files, ~270M tokens each) | 4, evenly spread: 13, 39, 65, 91 | ~1.1B |

- The total is about **4.9B tokens**, roughly 78% web and 22% Cosmopedia. *(The real run
  found 4.44B, 76% web: see "What the run found" below.)*
- Spreading the FineWeb-Edu files across the list covers crawls from many years instead of
  only the earliest.
- Only the `text` column is used.

### Stage 1: tokenize each input file (resumable)

For each of the 8 input files:
1. Download the parquet file (1.2–2.5 GB) to local disk.
2. Tokenize every document, using all CPU cores, and append `<|endoftext|>` after each one.
3. Write two files:
   - `<name>.tokens.bin`: little-endian `uint16`, all documents back to back;
   - `<name>.offsets.npy`: `int64`, the number of documents + 1, with document *i* at
     `offsets[i]:offsets[i+1]`.
4. Upload both to the dataset repo under `tokenized/<source>/`, offsets file **last**.
5. Delete the local parquet.

**Resuming:** an input whose offsets file is already in the repo is done and is skipped.
At most one input file's work (roughly 10–20 minutes) is lost to a disconnect.

### Stage 2: shuffle, split, shard (deterministic)

1. Download the stage-1 outputs. Memory-map the token files; never load them whole.
2. Build the list of every document as (input file, document index): about 4.7 million
   entries.
3. Shuffle the list with a fixed seed (**0**). The first documents in the shuffled order,
   up to about **10M tokens**, form the **validation set**. The rest is training.
   *(Claude's call: seed, validation size)* The shuffle must give the same order on any
   machine and any numpy version, for example by sorting documents on a keyed hash of
   (seed, file, document index) rather than relying on numpy's random generator, whose
   output may change between versions.
4. Write the documents in shuffled order into shards of **100M tokens** (200 MB; the last
   one is smaller). Training gets about 49 shards and validation 1. Documents run on
   across shard boundaries, so every shard is exactly full except the last.
   *(Claude's call)*
5. Upload them to `pretrain/train/00000.bin`, … and `pretrain/val/00000.bin`, then
   `pretrain/manifest.json` **last**.

**Rerunning:** the output depends only on the stage-1 files and the seed, so a rerun after
a disconnect produces identical shards. Shards already uploaded are skipped (after checking
their size), and the manifest goes up only when everything else is there.

**Cleanup:** once the manifest is up and `verify` passes, `tokenized/` is deleted from
the repo. This frees about 10 GB for `fish_m`'s data later. The deletion must also remove
the files from the repo's history, using Hugging Face's way of permanently deleting large
files. An ordinary delete commit keeps them in history, still counting against the 100 GB.

**Manifest contents:**
- tokenizer repo, revision and SHA-256;
- source repo, revision and the 8 file names;
- the seed;
- for train and val: document count, token count, and tokens per source;
- per shard: file name, token count and SHA-256;
- the fishgpt git commit that produced it.

Anything that changes from run to run, such as timings and dates, goes in a separate
`pretrain/run_log.json`, so the manifest itself is identical on a rerun.

### Chat data

From `HuggingFaceTB/smol-smoltalk` (460,341 training conversations, 24,229 test
conversations):

- **Format:** each conversation is rendered in the format the tokenizer's chat markers
  belong to:
  ```
  <|im_start|>system\n{content}<|im_end|>\n      (only if the conversation has one; ~15% do)
  <|im_start|>user\n{content}<|im_end|>\n
  <|im_start|>assistant\n{content}<|im_end|>\n
  ...
  ```
  There is **no default system prompt**. SmolLM2's own template inserts "You are a helpful
  AI assistant named SmolLM…", and we don't want fishgpt calling itself SmolLM. *(Claude's
  call)*
- **Mask:** a `uint8` per token. It is 1 on the tokens of each assistant reply and its
  closing `<|im_end|>`, and 0 everywhere else (system, user, the `<|im_start|>assistant\n`
  header, the newline after `<|im_end|>`). The mask is computed from character positions
  after encoding the whole rendered text once, so tokenization is exactly what the model
  will see. Where a token crosses the start or end of a reply, the builder chooses the
  rule; the run reports how many such tokens there were.
- **Dropped:** conversations with no assistant turn, an empty assistant turn, or roles
  other than system, user and assistant. The counts are reported.
- **Kept whole:** conversations are never cut. Sampled lengths: median 891 tokens, 42% over
  1,024, 1.1% over 2,048. How to handle long ones is up to the training design.
- **Kept as is:** the ~10% of coding conversations (`self-oss-instruct`). This is the
  tested recipe for small models. *(Claude's call)*
- **Stored as:** `chat/train.tokens.bin` (uint16), `chat/train.mask.bin` (uint8),
  `chat/train.offsets.npy` (int64), the same three for `test`, and `chat/manifest.json`.
  The manifest holds conversation and token counts, assistant-token counts, the dropped
  counts, checksums and the same tokenizer and source fields as above. Roughly 0.4B
  tokens, 1.2 GB.
- The order is left as in the source. Shuffling is the training loader's job here, because
  the set is small enough to index in memory.

### Hugging Face access

**Owner setup, once:**
1. Create a Hugging Face account if needed.
2. Create a **private** dataset repo named `fishgpt-data`.
3. Create a fine-grained token with read and write access to **that repo only**.
4. Save it in Colab's Secrets panel (the key icon) as `HF_TOKEN`, with notebook access on.

Never paste it into a cell or a chat.

**Code:**
- The notebook reads the secret with `google.colab.userdata.get("HF_TOKEN")` and passes it
  to the scripts through the environment, never as an argument.
- The scripts use `huggingface_hub` with the token from the environment. Error messages
  are checked to never contain it, as was done for the GitHub token.
- The repo ID (`<username>/fishgpt-data`) is a notebook variable.

### Code layout *(Claude's call)*

- `fishgpt/data/tokenizer.py`: loading the tokenizer, the special-token constants, the hash.
- `fishgpt/data/pretrain.py`: stage 1 (one parquet file → tokens + offsets) and stage 2
  (shuffle, split, shard, manifest).
- `fishgpt/data/chat.py`: rendering, masking, building the chat files.
- `fishgpt/data/hub.py`: upload, download and "is it done" checks, behind a small
  interface the tests can replace with a local folder.
- `fishgpt/data/shards.py`: reading manifests and memory-mapped shards, and `verify`.
- `prepare_data.py` (top level, like `gpu_check.py`): `!python -u prepare_data.py
  tokenize | mix | chat | verify`.
- `colab.ipynb`: a new section, "Prepare the data (CPU runtime)", with the secret check and
  one cell per command.
- `tests/test_data.py`. Test inputs are generated in a temporary folder, not committed.
- `.gitignore`: the line `data/` also matches `fishgpt/data/` (checked with
  `git check-ignore`), which would silently keep the new package out of git and off Colab.
  It becomes `/data/`.

### Checks

On the Mac (`pytest`), with small fake parquet files and the hub replaced by a local folder:

1. **Lossless:** decoding each document's tokens (minus the `<|endoftext|>`) gives back
   its text exactly, including non-English text, emoji and runs of whitespace.
2. **Nothing lost or duplicated:** every document appears exactly once across train and
   val, and the token totals match stage 1.
3. **Train and val are disjoint.**
4. **The shuffle is real:** an input sorted on purpose comes out spread across all shards.
5. **Deterministic:** the same inputs and seed produce byte-identical shards and
   manifest.
6. **Resumes:** stopped after *k* inputs, or after *k* shards, a rerun skips them and
   produces the same result as an uninterrupted run.
7. **Chat mask:** decoding the masked tokens gives exactly each assistant reply plus
   `<|im_end|>`. No system or user token is ever masked. Bad conversations are dropped and
   counted.
8. **Token range:** every ID is below 49,152, and the number of `<|endoftext|>` tokens
   equals the number of documents, even when documents and chat messages contain the
   literal strings `<|endoftext|>`, `<|im_start|>` or `<|im_end|>`. Those must stay
   ordinary text: no extra separator and no fake turn.
9. **The token stays secret:** a failed upload's error message doesn't contain it.

On Colab, after the real run (`prepare_data.py verify`, from a fresh runtime):

10. Download the manifests and shards and check every SHA-256 and token count.
11. Report the actual token counts per source, the share of Cosmopedia in each training
    shard (each should be close to the overall 22%), and the chat counts, drops and
    boundary-token count.
12. Decode and print a few random windows from train, val and chat, with the chat mask
    shown, for a human look.
13. Report how long each stage took on the CPU runtime.

## Left to the builder

- Batch sizes and parallelism for tokenizing; how downloads and uploads are retried.
- File names inside `tokenized/`.
- How `verify` lays out its report.
- The exact token-boundary rule for the chat mask (see above).
- Whether stage 2 writes and uploads shards one at a time or in small groups.
- Any detail not pinned down above that doesn't change the files the training loop will
  read.

## What the run found (2026-12-10)

The real run used code at 607d1d5, on a Colab High-RAM CPU runtime (8 vCPUs, 54.8 GB RAM).
It ran tokenize, mix, chat, then verify, with verify in a fresh, empty folder so that it
read only what was in the repo. Verify passed:
- every checksum matched;
- token counts, document counts and the chat mask agreed with the manifests;
- the sample windows and conversations read correctly.

**Pretraining tokens.** No file had an empty document.

| file | documents | tokens | time |
|---|---|---|---|
| fineweb-edu-dedup 29 | 812,684 | 822,253,477 | 14.7 min |
| fineweb-edu-dedup 88 | 812,684 | 811,697,903 | 13.8 min |
| fineweb-edu-dedup 146 | 812,684 | 840,480,144 | 14.3 min |
| fineweb-edu-dedup 205 | 812,683 | 880,227,991 | 15.3 min |
| cosmopedia-v2 13 | 376,289 | 270,760,435 | 5.3 min |
| cosmopedia-v2 39 | 376,289 | 270,817,789 | 6.6 min |
| cosmopedia-v2 65 | 376,288 | 270,973,858 | 5.5 min |
| cosmopedia-v2 91 | 376,288 | 271,092,440 | 5.3 min |
| **total** | **4,755,889** | **4,438,304,037** | |

- **Below the estimate.** Each FineWeb-Edu file came to 812–880M tokens with SmolLM's
  tokenizer, not the ~940M estimated. So the total is **4.44B, not 4.9B**, and the mix is
  75.6% web and 24.4% Cosmopedia.
- **Validation:** the first 10,639 shuffled documents, 10,000,120 tokens in 1 shard.
- **Training:** 4,745,250 documents, 4,428,303,917 tokens in 45 shards, about 8.9 GB as
  `uint16`. Each full training shard is 24.1–24.8% Cosmopedia, so the shuffle mixed the two
  sources evenly.

**Chat.** No conversation was dropped, and no token straddled a mask boundary.
- **Train:** 460,341 conversations, 412,965,502 tokens, of which 297,946,154 (72.1%) are
  trained on.
- **Test:** 24,229 conversations, 21,594,156 tokens, of which 15,630,227 (72.4%) are trained
  on.

**Time on the CPU runtime.** The whole run took 2 h 15 min and cost about 0.6 compute units.
- tokenize: 81.2 min
- mix: 26.1 min
- chat: 24.7 min
- verify: 2.9 min

**Cleanup (same day, with the owner's OK).** `cleanup` ran verify again, which passed, then
deleted `tokenized/` and purged its large files. It took 1.8 min.
- **What's left:** the repo now holds only `pretrain/` (48 files) and `chat/` (8 files),
  10.18 GB of stored large files in all.
- **History rewritten:** Hugging Face's permanent delete rewrites history by default. The
  16 "Add tokenized/…" commits and the delete commit are gone, and 58 commits remain. So
  the repo's commit hashes changed. Nothing pins them.
- **A first attempt was lost:** its VM vanished within 5 minutes of starting. Rerunning was
  safe, because cleanup carries on from wherever it stopped.

**How it was run (Colab CLI).** These lessons apply to any later CLI-driven session.
- **Token hand-off:** a kernel started from the CLI can't read Colab Secrets. The browser
  also couldn't attach to a CLI-made VM on this account: `colab url` gave it a new runtime.
  So the HF token came over locked. The VM made a one-time RSA key. A cell in a separate
  browser notebook encrypted `HF_TOKEN` with the public half, and the owner pasted the
  result. The VM unlocked it into a root-only file and deleted the key.
- **Idle shutdown:** Colab shuts an idle CLI VM down after about 50 minutes.
- **Dropped connections:** a long `colab exec` can lose its connection, and the cell then
  stops.
- **What worked:** running the job as a detached process on the VM, with a short
  `colab exec` check-in from the Mac every 5 minutes. That kept the VM alive and showed
  progress.
- **Token permissions:** a fine-grained token's entry for one repo overrides its
  account-wide access. An entry with no permissions ticked hides that repo, and Hugging Face
  answers 404.
- **VMs can vanish:** two CLI VMs disappeared within minutes with no error, both around the
  time a browser Colab runtime was in use or being deleted. The cause wasn't found. Every
  step has to be safe to rerun, and long runs need a check that notices a lost VM.

## For the next design (training)

- Pretraining shards are read in order. A position in the data is (shard, offset), which
  makes exact resume simple.
- Context length: 42% of chat conversations don't fit in 1,024 tokens. At least the chat
  stage probably wants 2,048, and pretraining (or its last part) may need to match.
- How long the `fish_s` run is depends on the speed test on the A100, G4 and H100 (with
  the owner's OK for each session). 4.44B pretraining tokens are available (4.43B train,
  10M validation).
- Whether to mix some chat data into the end of pretraining.
- GPU sessions download `pretrain/` (~8.9 GB) and `chat/` from Hugging Face at the start.

## Development history: v1 (`fish_s`) → v2 (`Fish-1000` on G4)

*Added 2026-12-19, before expanding the corpus for the 1,000 CU G4 campaign (`docs/superpowers/plans/2026-12-19-fish-1000-g4-plan.md`).*

### What v1 produced (preserved as historical record)

- **Pretraining (`pretrain/`, v1):** 4,755,889 documents / **4,438,304,037 tokens** (~8.9 GB as `uint16`), 75.6% `fineweb-edu-dedup` (4 shards: 29, 88, 146, 205) and 24.4% `cosmopedia-v2` (4 shards: 13, 39, 65, 91), from `HuggingFaceTB/smollm-corpus@3ba9d605774198c5868892d7a8deda78031a781f`. Split into 45 training shards (4.428B tokens) and 1 validation shard (10.0M tokens).
- **Chat (`chat/`, v1):** `HuggingFaceTB/smol-smoltalk@f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc` — 460,341 train conversations (412.97M tokens, 297.95M assistant tokens) and 24,229 test conversations (21.59M tokens).
- **Model trained on v1:** `fish_s` (87.5M dense) trained on a Colab L4 (~40 h pretrain + ~7.5 h chat, ~130 CU total), saved as `runs/chat-fish_s/final.pt` (step 1,527, chat eval loss **1.2821**). That checkpoint remains untouched and loadable by `chat.py`.

### Why v1's pretraining shards are purged for v2

Hugging Face's free private dataset cap is **100 GB**. Moving from `fish_s` (87.5M on L4) to a 1,000 CU G4 run (`fish_l` 465.4M dense or `fish_m_moe` 1.43B / 227M active) requires **~16B–25B unique pretraining + annealing tokens (~32–50 GB)** plus ~12–35 GB peak headroom for mirrored checkpoints. To avoid losing provenance when freeing the ~8.9 GB of v1 `pretrain/` shards:

1. `prepare_data.py purge-v1` copies the tiny v1 JSON manifests and run logs (`pretrain/manifest.json`, `pretrain/run_log.json`, `chat/manifest.json`, `chat/run_log.json`) into `history/v1/` in the dataset repo (<100 KB total) **before** permanently purging `pretrain/` (and any leftover `tokenized/`).
2. `V1_PRETRAIN_INPUTS` (aliased as `PRETRAIN_INPUTS`) remains pinned in `fishgpt/data/pretrain.py`, so v1 is reproducible byte-for-byte at any time.

### What v2 changes

- **100% direct-text ungated public sources** (no S3 `blob_id` fetches): adds `HuggingFaceTB/finemath` (`finemath-4plus`), `OpenCoder-LLM/opc-fineweb-code-corpus` (direct-text code), and `HuggingFaceTB/smoltalk2` (`Mid`, `SFT`, `Preference`) alongside `fineweb-edu-dedup` and `cosmopedia-v2`.
- **Two-stage WSD split (pure `no_think`):** disjoint `pretrain/` (~16B base tokens, 46% edu / 24% cosmopedia / 15% math / 15% code) and `anneal/` (~4B WSD decay tokens: cosmopedia + finemath-4plus + code + clean `smoltalk2` `no_think` science/instruction/Q&A + optional Mac Studio `Muse Glimmer 1.5` distilled knowledge JSONL — no R1 `<think>` backtracking dumps).
- **Local-disk shuffle (`--local-mix`):** `stage1` can keep tokenized intermediates on Colab High-RAM CPU's local disk so `stage2` uploads only final 100M-token shards—eliminating the 2× Hugging Face storage peak.
- **Direct-answer SFT (`chat_v2/`):** 19 curated English `no_think` subsets of `HuggingFaceTB/smoltalk2` `SFT` (max 4,096 tokens, stripping any stray `<think>` tags) merged with Mac Studio `Muse Glimmer 1.5` verified knowledge, math, code, and chat traces (inline step-by-step explanations where helpful, zero `<think>` tags).

### What the v2 pretraining run found (2026-12-20)

Ran on Colab High-RAM CPU (`8 vCPUs`, `50 GiB RAM`, `226 GB` disk, `0.26 CU/hr`) against `Thomasche/fishgpt-data`. Total cost: **~1.39 compute units** (~4.1 hours end-to-end).

1. **`purge-v1` (1.9 min):** archived `pretrain/manifest.json`, `pretrain/run_log.json`, `chat/manifest.json`, and `chat/run_log.json` to `history/v1/` before permanently purging v1 `pretrain/`.
2. **`tokenize-v2 --scale 1.0` (174.9 min):** 57 pinned ungated direct-text Parquet files, 0 skipped documents.
3. **`mix-v2 --scale 1.0` (32.8 min on batched resume after adding 20-shard Hub commits to stay under HF's 128 commits/hour limit):**
   - **Total:** `17,818,956` documents, **`15,938,299,307` tokens** (~31.9 GB as `uint16`).
   - **Train:** `17,807,835` documents, **`15,928,298,894` tokens** in `160` shards:
     - `fineweb-edu-dedup`: `7,512,973,374` tokens (**47.2%**; `46.0%–48.4%` across full shards)
     - `cosmopedia-v2`: `3,789,871,676` tokens (**23.8%**; `23.3%–24.2%` across full shards)
     - `finemath-4plus`: `2,731,661,450` tokens (**17.1%**; `16.0%–18.6%` across full shards)
     - `opc-code`: `1,893,792,394` tokens (**11.9%**; `11.5%–12.4%` across full shards)
   - **Validation:** `11,121` documents, **`10,000,413` tokens** in `1` shard (`pretrain/val/00000.bin`).
4. **`cleanup` (6.6 min):** `verify` passed (all 161 pretrain shards + v1 chat files matched SHA-256, token counts, document counts, and masks), then `tokenized/` was permanently purged (0 files remaining; `pretrain/` 163 files, `chat/` 8 files, `history/v1/` 4 files, `runs/` 9 files).
