# Chatting with fishgpt: design

*Short design (a small change). Approved by the owner on 2026-12-13.*

## Why

Pretraining and the chat stage (SFT) are done. The owner wants to talk to the finished model
to see what it can and can't do, before deciding on a preference stage (DPO). The training
samples (three fixed prompts, greedy, 40 tokens) are too narrow and too jumpy for that.

## Goals

- A chat page in the browser on the owner's Mac, from the downloaded `final.pt`, with no GPU.
- Replies appear word by word as they are generated.
- Settings the owner can try: a system prompt (empty by default, as in training),
  temperature (default 0.7; 0 means always the top token, like the training samples),
  top-p (default 0.9) and the longest reply (default 256 tokens). A button clears the chat.
- The prompt is built exactly as the chat stage's training data was, token for token.
- The same chat on Colab, as a plain type-and-reply cell.

## Non-goals

- Saving chats, comparing models side by side, serving other people.
- A repetition penalty. Add it only if loops are still a problem with sampling on.
- The flash-linear-attention kernel on the Mac (there is no CUDA there).

## Anti-goals

- Anything reachable from outside the Mac: the page listens on 127.0.0.1 only and never
  makes a public (share) link. On Colab, Gradio makes a public link by default, which is why
  the Colab version is a plain cell instead.
- A prompt format that differs from training in any token.

## Constraints

- `final.pt` holds `{"model", "model_config", "train_config", ...}`; the model is rebuilt
  from `model_config` alone. The file is downloaded, so it is read with `weights_only=True`.
- The chat stage trained on 2,048-token rows. Prompt plus reply must fit in that.
- The Mac has no Hugging Face sign-in; the owner downloads `final.pt` in the browser to
  `runs/chat-fish_s/final.pt` (ignored by git).
- Gradio is Mac-only: it goes in `requirements-dev.txt`, never in `requirements.txt`.

## Approaches

1. **Browser window with Gradio** (picked by the owner): a chat page at 127.0.0.1:7860 with
   streaming and sliders, in a few dozen lines. Costs one new package.
2. Terminal chat: no new package, commands like `/temp`; less of an interface.
3. Both, sharing one core: more code and tests than the owner needs now.

## How it is built

- `fishgpt/chatbot.py`, the core, with no Gradio in it:
  - load `final.pt` into an eval-mode model on a chosen device;
  - build prompt ids for a list of messages: each message as
    `<|im_start|>{role}\n{content}<|im_end|>\n`, then `<|im_start|>assistant\n`, encoded the
    way `fishgpt.data.chat.render` encodes them;
  - drop the oldest turns (never the system prompt) until the prompt plus the longest reply
    fits in 2,048 tokens;
  - stream the reply: one token at a time with the caches, stopping at `<|im_end|>` or the
    length limit, yielding the text so far (holding back an incomplete character).
- `chat.py` at the repo root: the Gradio page (`ChatInterface` with the settings as extra
  inputs), launched on 127.0.0.1 with no share link, opening the browser. Arguments: the
  path to `final.pt` (default `runs/chat-fish_s/final.pt`), `--device`, `--port`.
- A Colab cell: load `/content/runs/chat-fish_s/final.pt`, or download it from the dataset
  repo with the token from Colab Secrets, then a type-and-reply loop.

## Left to the builder

- CPU or MPS on the Mac, by measuring which generates faster (Claude's call).
- Names: `fishgpt/chatbot.py` and `chat.py` (Claude's call).
- Whether streaming reuses `generate()`'s loop or sits beside it, as long as greedy
  streaming gives exactly what `generate()` gives.
