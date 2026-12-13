# Chat Interface Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A browser chat page on the Mac (and a plain chat cell on Colab) for talking to the trained fishgpt chat model from its `final.pt`.

**Architecture:** A Gradio-free core in `fishgpt/chatbot.py` loads the weights, builds prompts exactly as the chat stage's data was rendered, trims long chats to the 2,048-token window and streams the reply. `fishgpt/generate.py` gains a one-token-at-a-time `stream()`. `chat.py` at the repo root wraps the core in a Gradio `ChatInterface` bound to 127.0.0.1.

**Tech Stack:** Python 3.12, PyTorch 2.15, the SmolLM tokenizer (`fishgpt.data.tokenizer`), Gradio 6.33.0 (Mac only), pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-chat-interface-design.md`

## Global Constraints

- The page listens on `127.0.0.1` only, with `share=False`. Never a public link.
- Gradio goes in `requirements-dev.txt` (`gradio==6.33.0`), never in `requirements.txt`.
- `final.pt` is read with `torch.load(..., map_location="cpu", weights_only=True)`.
- Prompt format, token for token: each message `<|im_start|>{role}\n{content}<|im_end|>\n`, then `<|im_start|>assistant\n`; strings encoded as `fishgpt.data.chat.render` encodes them (`f"{role}\n{content}"` as one piece, `"\n"` as another).
- Window: prompt + longest reply ≤ 2,048 tokens. The system prompt is never dropped.
- Defaults: system prompt empty (no system message), temperature 0.7, top-p 0.9, longest reply 256 tokens.
- Weights path default: `runs/chat-fish_s/final.pt`.
- Python is `.venv/bin/python`; tests run with `.venv/bin/python -m pytest`.
- No commits unless the owner asks (the owner's standing rule); leave `fishgpt/layers.py` and `legacy/` untouched.

## Review Focus

1. **The wrong `final.pt`** (the pretrained model, not the chat one): the page and terminal say so plainly. Test: `test_a_pretrained_file_gets_a_warning` (Task 3).
2. **A single message longer than the window:** the reply says it's too long; nothing crashes. Test: `test_a_message_too_long_is_answered_not_crashed` (Task 3).
3. **Gradio's history in another shape** (content as a string, as a list of text parts, or `None`): read correctly. Test: `test_history_messages_reads_every_content_shape` (Task 3).
4. **Emoji or non-English text mid-stream:** never shows a half character (`"�"`). Test: `test_reply_never_shows_half_a_character` (Task 2).
5. **Port 7860 already taken:** no fixed port unless `--port` is given, so Gradio picks the next free one. Test: `test_launch_is_local_only` (Task 3).

---

### Task 1: Load the weights, build prompts, fit the window

**Files:**
- Create: `fishgpt/chatbot.py`
- Test: `tests/test_chatbot.py`

**Interfaces:**
- Consumes: `fishgpt.data.tokenizer.encode`, `IM_START_ID`, `IM_END_ID` (wherever `train.py` imports them from); `fishgpt.config.FishConfig`; `fishgpt.model.FishGPT`.
- Produces:
  - `CONTEXT = 2048`
  - `class TooLong(ValueError)`
  - `load(path: str | Path, device: str | torch.device = "cpu") -> tuple[FishGPT, dict]`: eval-mode model; info dict with keys `stage`, `step`, `eval_loss` (from `train_config["stage"]`, `step`, `eval_loss`; `None` when missing).
  - `prompt_ids(messages: list[dict]) -> list[int]`
  - `fit(messages: list[dict], max_new_tokens: int, context: int = CONTEXT) -> list[dict]`

- [ ] **Step 1: Write the failing tests** (tiny model config: copy `TINY` from `tests/test_train_cli.py`)

```python
def test_prompt_matches_the_training_format():
    convo = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi!"},
             {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "What is 2+2?"}]
    full = render(convo + [{"role": "assistant", "content": "Four."}]).ids.tolist()
    ids = prompt_ids(convo)
    assert full[:len(ids)] == ids and ids[-1] != IM_END_ID

def test_fit_drops_the_oldest_turns_and_keeps_the_system_prompt():
    system = {"role": "system", "content": "Be brief."}
    turns = [{"role": r, "content": f"{r} {i} " + "word " * 40} for i in range(6) for r in ("user", "assistant")]
    kept = fit([system, *turns, {"role": "user", "content": "last"}], max_new_tokens=50, context=300)
    assert kept[0] == system and kept[-1]["content"] == "last" and kept[1]["role"] == "user"
    assert len(prompt_ids(kept)) + 50 <= 300 and len(kept) < 14

def test_fit_leaves_a_short_chat_alone(): ...  # fit(convo, 256) == convo

def test_fit_refuses_a_message_too_long_for_the_window():
    with pytest.raises(TooLong, match="too long"):
        fit([{"role": "user", "content": "word " * 3000}], max_new_tokens=256)

def test_load_gives_back_the_saved_model(tmp_path):
    model = FishGPT(FishConfig(**TINY, mtp_num_layers=0))
    torch.save({"model": model.state_dict(), "model_config": asdict(model.config),
                "train_config": {"stage": "chat"}, "step": 7, "eval_loss": 1.5}, tmp_path / "final.pt")
    loaded, info = load(tmp_path / "final.pt")
    assert not loaded.training and info == {"stage": "chat", "step": 7, "eval_loss": 1.5}
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), loaded.state_dict().values()))
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/test_chatbot.py -q`
Expected: FAIL (`ModuleNotFoundError: fishgpt.chatbot`)

- [ ] **Step 3: Implement `fishgpt/chatbot.py`**

`fit` drops from the front (after a leading system message) one message at a time until it fits, then keeps dropping until the first non-system message is a user turn; if only the system prompt and the last user message are left and it still doesn't fit, raise `TooLong("That message is too long for fishgpt's 2,048-token window.")` (use the real `context` in the text).

- [ ] **Step 4: Run them to see them pass**

Run: `.venv/bin/python -m pytest tests/test_chatbot.py -q`
Expected: all pass

---

### Task 2: Stream the reply

**Files:**
- Modify: `fishgpt/generate.py`
- Modify: `fishgpt/chatbot.py`
- Test: `tests/test_chatbot.py`

**Interfaces:**
- Consumes: Task 1's `fit`, `prompt_ids`.
- Produces:
  - `fishgpt.generate.stream(model, input_ids: torch.Tensor, max_new_tokens: int, temperature: float = 0.0, top_k: int | None = None, top_p: float | None = None, eos_token_id: int | None = None, generator: torch.Generator | None = None) -> Iterator[int]`: one prompt (`input_ids` is `[1, n]`); yields each new token id; stops at `eos_token_id` (not yielded) or after `max_new_tokens`.
  - `fishgpt.chatbot.reply(model, messages: list[dict], temperature: float = 0.7, top_p: float = 0.9, max_new_tokens: int = 256, generator: torch.Generator | None = None) -> Iterator[str]`: fits the messages, then yields the whole reply text so far after each token whose decoded text doesn't end in `"�"`, and always yields the final text last (even `""`). Runs on the model's device, under `torch.no_grad()`. Raises `TooLong` from `fit`.

- [ ] **Step 1: Write the failing tests**

```python
def test_greedy_streaming_gives_what_generate_gives():
    torch.manual_seed(0); model = FishGPT(FishConfig(**TINY, mtp_num_layers=0)).eval()
    ids = torch.tensor([prompt_ids([{"role": "user", "content": "Hi"}])])
    want = generate(model, ids, 12)[0, ids.shape[1]:].tolist()
    assert list(stream(model, ids, 12)) == want

# A scripted stand-in model: its logits always pick the next token of `script`.
def test_reply_stops_at_the_end_of_the_turn():
    a, b = encode(["Hello", " there"])
    texts = list(reply(Scripted([*a, *b, IM_END_ID, *a]), [{"role": "user", "content": "Hi"}], temperature=0))
    assert texts[-1] == "Hello there"
    assert all(later.startswith(earlier) for earlier, later in zip(texts, texts[1:]))

def test_reply_never_shows_half_a_character():
    script = encode(["🐟 fish 日本"])[0]
    texts = list(reply(Scripted([*script, IM_END_ID]), [{"role": "user", "content": "Hi"}], temperature=0))
    assert texts[-1] == "🐟 fish 日本" and not any("�" in t for t in texts)

def test_reply_stops_at_the_longest_reply(): ...  # Scripted with no IM_END_ID, max_new_tokens=3 -> decode(script[:3])
```

`Scripted(script)` lives in the test file: an `nn.Module` with `config.num_layers = 1`, one dummy parameter (so `next(model.parameters()).device` works), and `forward(input_ids, cache=None)` returning an object whose `.logits` is `[1, n, VOCAB_SIZE]` with a large value at the next script token (it counts its own calls; the first call is the prompt).

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/test_chatbot.py -q`
Expected: the four new tests FAIL (`ImportError: stream` / `reply`)

- [ ] **Step 3: Implement `stream` and `reply`**

`stream` may share `generate`'s loop or sit beside it; `generate`'s behavior and its existing tests must not change.

- [ ] **Step 4: Run the chat tests and the model tests**

Run: `.venv/bin/python -m pytest tests/test_chatbot.py tests/test_model.py -q`
Expected: all pass

---

### Task 3: The browser page

**Files:**
- Create: `chat.py`
- Modify: `requirements-dev.txt` (add `gradio==6.33.0   # chat.py, the browser chat (Mac only)`)
- Test: `tests/test_chat_app.py` (start with `gr = pytest.importorskip("gradio")`)

**Interfaces:**
- Consumes: Task 1's `load`, `TooLong`; Task 2's `reply`.
- Produces:
  - `DEFAULT_WEIGHTS = "runs/chat-fish_s/final.pt"`
  - `history_messages(history: list) -> list[dict]`: Gradio history to `{"role", "content": str}` dicts; content that is a list of parts keeps the text parts joined; entries with no text are skipped.
  - `make_respond(model) -> Callable[[str, list, str, float, float, int], Iterator[str]]`: arguments `(message, history, system, temperature, top_p, max_new_tokens)`; adds the system message only when `system.strip()` is non-empty; yields `reply`'s texts; on `TooLong` yields its message instead.
  - `build_app(model, info: dict) -> gr.ChatInterface`: title `fishgpt`; description shows stage, step and val loss, plus a warning line when `info["stage"] != "chat"`; extra inputs: system prompt textbox, temperature slider 0–1.5 (0.7), top-p slider 0.1–1.0 (0.9), longest-reply slider 16–1024 step 16 (256).
  - `main(argv: list[str] | None = None) -> int`: args `weights` (default `DEFAULT_WEIGHTS`), `--device` (default: the faster one, see Step 5), `--port` (default `None`). A missing file prints how to get it (the Hugging Face path `runs/chat-fish_s/final.pt` and where to save it) and returns 2. Otherwise loads, prints a warning for a non-chat stage, and calls `launch(server_name="127.0.0.1", server_port=port, share=False, inbrowser=True)`.

- [ ] **Step 1: Install Gradio and record it**

Run: `uv pip install --python .venv/bin/python gradio==6.33.0` and add the line to `requirements-dev.txt`.
Expected: `.venv/bin/python -c "import gradio; print(gradio.__version__)"` prints `6.33.0`. Check the installed `ChatInterface` signature and history format before Step 3.

- [ ] **Step 2: Write the failing tests**

```python
def test_history_messages_reads_every_content_shape():
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
               {"role": "assistant", "content": None}]
    assert history_messages(history) == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]

def test_respond_answers_with_growing_text(tiny_model): ...  # texts = list(make_respond(m)("Hi", [], "", 0.0, 0.9, 5)); prefixes, non-empty list

def test_a_message_too_long_is_answered_not_crashed(tiny_model):
    texts = list(make_respond(tiny_model)("word " * 3000, [], "", 0.7, 0.9, 256))
    assert "too long" in texts[-1]

def test_a_missing_file_says_where_to_put_it(tmp_path, capsys):
    assert main([str(tmp_path / "nope.pt")]) == 2 and "runs/chat-fish_s/final.pt" in capsys.readouterr().out

def test_launch_is_local_only(saved_chat_model, monkeypatch):  # monkeypatch gr.ChatInterface.launch to record kwargs
    assert main([str(saved_chat_model)]) == 0
    assert kwargs["server_name"] == "127.0.0.1" and kwargs["share"] is False and kwargs["server_port"] is None

def test_a_pretrained_file_gets_a_warning(saved_pretrain_model, monkeypatch, capsys): ...  # "pretrain" in output, launch still called
```

Fixtures `tiny_model`, `saved_chat_model`, `saved_pretrain_model` build the `TINY` model and save it in `final.pt`'s layout with `train_config={"stage": ...}`.

- [ ] **Step 3: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/test_chat_app.py -q`
Expected: FAIL (`ModuleNotFoundError: chat`)

- [ ] **Step 4: Implement `chat.py`**

- [ ] **Step 5: Pick the default device by measuring**

Time 100 tokens from `reply` with `fish_s` random weights on `cpu` and on `mps`; the faster one becomes `--device`'s default (falling back to `cpu` when MPS isn't available). Note both numbers for the README.

- [ ] **Step 6: Run the tests, then the whole quick suite**

Run: `.venv/bin/python -m pytest tests/test_chat_app.py -q && .venv/bin/python -m pytest -m "not slow" -q`
Expected: all pass

- [ ] **Step 7: Start the page for real**

Run `chat.py` on a saved tiny model in the background, fetch `http://127.0.0.1:<port>/` with curl, expect HTTP 200, then stop it. With the owner's real `final.pt` in place, send one message through the page and read the reply.

---

### Task 4: Colab cell and README

**Files:**
- Modify: `colab.ipynb` (after the chat-training cell)
- Modify: `README.md` (new "Chatting with the model" section after "Training")

- [ ] **Step 1: Add the Colab cells**

A markdown cell, "## Chat with the model", then a code cell that: uses `/content/runs/chat-fish_s/final.pt` if it exists, else downloads `runs/chat-fish_s/final.pt` from `os.environ["FISHGPT_DATA_REPO"]` (`repo_type="dataset"`, token from `os.environ["HF_TOKEN"]`); loads on CUDA if available; then loops on `input("you> ")` until an empty line or `/quit`, printing each reply as it streams (print only the new part of each text, `end=""`, `flush=True`) and keeping the chat in `messages`.

- [ ] **Step 2: Check the notebook still parses and the cell compiles**

Run: `.venv/bin/python -c "import json, ast; nb = json.load(open('colab.ipynb')); [ast.parse(''.join(l for l in c['source'] if not l.lstrip().startswith(('!', '%')))) for c in nb['cells'] if c['cell_type'] == 'code']; print('ok')"`
Expected: `ok`

- [ ] **Step 3: README section**

How to get `final.pt` (download icon on Hugging Face, save to `runs/chat-fish_s/final.pt`), `.venv/bin/python chat.py`, the settings and what temperature does, that it is local-only, the measured CPU/MPS speeds, and the Colab cell.
