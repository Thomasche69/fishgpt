"""Distill clean, direct-answer knowledge, math, code, and chat data from a local Muse Glimmer 1.5
server on your Mac Studio (0 Colab CU) — WITHOUT `<think>` tags.

Connects to any OpenAI-compatible `/v1/chat/completions` endpoint (llama-server, mlx_lm.server,
LM Studio, Ollama, vLLM, muse-inference), explicitly requests direct answers (with clean visible
step-by-step work for math/code), strips any stray `<think>...</think>` blocks, verifies math and
Python outputs programmatically, validates every kept row against fishgpt's exact SmolLM tokenizer,
and writes resumable JSONL usable in BOTH `prepare_data.py anneal --extra-jsonl ...` and
`prepare_data.py chat-v2 --extra-jsonl ...`.

Examples:
    python scripts/distill_glimmer.py check
    python scripts/distill_glimmer.py knowledge --out data/glimmer_knowledge.jsonl --limit 20
    python scripts/distill_glimmer.py math --out data/glimmer_math.jsonl --limit 20
    python scripts/distill_glimmer.py code --out data/glimmer_code.jsonl --limit 20
    python scripts/distill_glimmer.py chat --input prompts.jsonl --out data/glimmer_chat.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Callable

# Allow running `python scripts/distill_glimmer.py` directly from the repo root.
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fishgpt.data.chat import BadConversation, render_clean

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_HASH_ANSWER_RE = re.compile(r"####\s*([^\n]+)")
REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "omit")

KNOWLEDGE_SYSTEM = (
    "Answer the question directly and accurately in 1 concise paragraph (3–5 clear sentences, "
    "plain textbook prose). Avoid headings, long bullet lists, filler, meta-commentary, or <think> tags."
)

MATH_SYSTEM = (
    "Solve the math problem cleanly and directly with brief, clear step-by-step arithmetic "
    "(no rambling and no <think> tags). End your response with \\boxed{answer}."
)

CODE_SYSTEM = (
    "Solve the Python task cleanly and directly (no <think> tags). Give a 1-sentence explanation "
    "followed by one minimal, idiomatic ```python ... ``` code block implementing the exact "
    "function required (no unnecessary helper classes or boilerplate)."
)

CHAT_SYSTEM = (
    "Be accurate, concise, and helpful. Answer directly without <think> tags or filler. "
    "If you do not know a specific fact, say so plainly."
)


@dataclass(frozen=True)
class PromptItem:
    id: str
    domain: str  # "knowledge", "math", "code", "chat"
    prompt: str
    expected: str | list[str] | None = None  # optional ground truth (math answer or Python asserts)
    context: str | None = None  # optional reference fact/support for knowledge grounding


# ---- OpenAI-compatible HTTP client -----------------------------------------------------------


class APIError(RuntimeError):
    """HTTP or transport failure talking to the OpenAI-compatible server."""

    def __init__(self, message: str, *, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


def _auth_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _http_json(
    url: str,
    *,
    payload: dict | None = None,
    timeout: float = 180.0,
    api_key: str | None = None,
) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    method = "POST" if payload is not None else "GET"
    req = urllib.request.Request(url, data=data, headers=_auth_headers(api_key), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = ""
        try:
            raw = e.read().decode("utf-8", errors="replace").strip()
        except Exception:  # noqa: BLE001
            pass
        raise APIError(f"HTTP {e.code} from {url}: {raw[:300] or e.reason}", status=e.code, body=raw) from e
    except urllib.error.URLError as e:
        raise APIError(f"Cannot reach {url}: {e.reason}") from e


def list_models(base_url: str, *, timeout: float = 15.0, api_key: str | None = None) -> list[str]:
    """GET `/models` and return available model IDs."""
    body = _http_json(base_url.rstrip("/") + "/models", timeout=timeout, api_key=api_key)
    return [str(m["id"]) for m in body.get("data", []) if isinstance(m, dict) and m.get("id")]


def resolve_model(
    base_url: str,
    model: str,
    *,
    timeout: float = 15.0,
    api_key: str | None = None,
) -> tuple[str, list[str]]:
    """Resolve `model='auto'` against `/models` (preferring Muse Glimmer 1.5)."""
    if model and model.lower() != "auto":
        return model, []
    models = list_models(base_url, timeout=timeout, api_key=api_key)
    if not models:
        raise APIError(f"Server at {base_url} returned no models from /models.")
    for m in models:
        low = m.lower()
        if "glimmer" in low and ("1.5" in low or "1_5" in low or "1-5" in low):
            return m, models
    for m in models:
        if "glimmer" in m.lower():
            return m, models
    non_embed = [m for m in models if "embed" not in m.lower()]
    return (non_embed[0] if non_embed else models[0]), models


def call_chat_api_raw(
    base_url: str,
    model: str,
    messages: list[dict],
    *,
    temperature: float = 0.6,
    top_p: float | None = None,
    max_tokens: int = 1200,
    reasoning_effort: str | None = "low",
    timeout: float = 300.0,
    api_key: str | None = None,
) -> tuple[str, dict]:
    """POST `/chat/completions` in minimal-reasoning / direct mode and return `(clean_content, meta)`."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if reasoning_effort and reasoning_effort != "omit":
        payload["reasoning_effort"] = reasoning_effort
    body = _http_json(url, payload=payload, timeout=timeout, api_key=api_key)
    choice = body["choices"][0]
    msg = choice["message"]
    content = _strip_think((msg.get("content") or "").strip())
    meta = {
        "finish_reason": choice.get("finish_reason"),
        "usage": body.get("usage") or {},
        "reasoning_len": len((msg.get("reasoning_content") or msg.get("reasoning") or "").strip()),
    }
    return content, meta


def call_chat_api(
    base_url: str,
    model: str,
    messages: list[dict],
    *,
    temperature: float = 0.6,
    top_p: float | None = None,
    max_tokens: int = 1200,
    reasoning_effort: str | None = "low",
    timeout: float = 300.0,
    api_key: str | None = None,
) -> str:
    """POST `/chat/completions` in direct (low/no-thinking) mode and return clean assistant content."""
    content, _ = call_chat_api_raw(
        base_url,
        model,
        messages,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
        api_key=api_key,
    )
    return content


# ---- programmatic verifiers ------------------------------------------------------------------


def _extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last `\\boxed{...}` with balanced braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth, i = 1, start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else None


def _strip_think(text: str) -> str:
    # Also handle servers that emit an unclosed leading `<think>...</think>` or stray tags cleanly.
    return _THINK_RE.sub("", text).strip()


def _parse_number(raw: str) -> Fraction | None:
    """Parse an integer, decimal, percentage, or simple `a/b` or `\\frac{a}{b}` fraction."""
    s = raw.strip().rstrip(".")
    s = s.replace(",", "").replace("$", "").replace("\\%", "%").strip()
    if s.startswith("+"):
        s = s[1:]
    m = re.fullmatch(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if m:
        num, den = _parse_number(m.group(1)), _parse_number(m.group(2))
        return num / den if num is not None and den is not None and den != 0 else None
    if "/" in s and s.count("/") == 1:
        a, b = s.split("/")
        num, den = _parse_number(a), _parse_number(b)
        return num / den if num is not None and den is not None and den != 0 else None
    pct = s.endswith("%")
    if pct:
        s = s[:-1].strip()
    try:
        val = Fraction(Decimal(s))
        return val / 100 if pct else val
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def extract_math_answer(text: str) -> str | None:
    visible = _strip_think(text)
    boxed = _extract_last_boxed(visible)
    if boxed is not None:
        return boxed
    hashes = _HASH_ANSWER_RE.findall(visible)
    if hashes:
        return hashes[-1].strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?%?", visible)
    return nums[-1] if nums else None


def verify_math_answer(reply: str, expected: str) -> bool:
    """True if the final visible answer in `reply` matches `expected` numerically or canonically."""
    exp_hashes = _HASH_ANSWER_RE.findall(expected)
    target = exp_hashes[-1].strip() if exp_hashes else expected.strip()
    got = extract_math_answer(reply)
    if got is None:
        return False
    n_got, n_exp = _parse_number(got), _parse_number(target)
    if n_got is not None and n_exp is not None:
        return n_got == n_exp
    norm = lambda s: re.sub(r"\s+", "", s).lower().strip(".")
    return norm(got) == norm(target)


def verify_knowledge_answer(reply: str, expected: str) -> bool:
    """Soft factual check for grounded QA datasets (e.g. SciQ): confirms the expected term appears."""
    needle = re.sub(r"\s+", " ", expected).strip().lower()
    if not needle:
        return True
    hay = re.sub(r"\s+", " ", _strip_think(reply)).lower()
    return needle in hay


def extract_python_code(reply: str) -> str | None:
    visible = _strip_think(reply)
    blocks = _PYTHON_FENCE_RE.findall(visible)
    return blocks[-1].strip() if blocks else None


def verify_python_code(reply: str, tests: list[str], timeout: float = 3.0) -> bool:
    """Execute extracted Python code followed by `tests` in an isolated subprocess with a timeout."""
    code = extract_python_code(reply)
    if not code or not tests:
        return False
    script = code + "\n\n" + "\n".join(tests) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        script_path = Path(f.name)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"},
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False
    finally:
        script_path.unlink(missing_ok=True)


# ---- prompt loaders --------------------------------------------------------------------------


def load_prompts(domain: str, input_jsonl: Path | None = None, limit: int | None = None) -> list[PromptItem]:
    items: list[PromptItem] = []
    if input_jsonl is not None:
        with open(input_jsonl) as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                prompt = row.get("prompt") or row.get("question") or row.get("topic") or row.get("text")
                if not prompt:
                    continue
                item_id = str(row.get("id", f"{domain}-{idx:06d}"))
                expected = row.get("tests") if domain == "code" else row.get("answer")
                items.append(PromptItem(id=item_id, domain=domain, prompt=prompt, expected=expected, context=row.get("context")))
    elif domain == "knowledge":
        from datasets import load_dataset

        ds = load_dataset("allenai/sciq", split="train")
        for idx, row in enumerate(ds):
            items.append(PromptItem(
                id=f"sciq-{idx:05d}",
                domain="knowledge",
                prompt=row["question"],
                expected=row.get("correct_answer"),
                context=(row.get("support") or "").strip() or None,
            ))
    elif domain == "math":
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="train")
        for idx, row in enumerate(ds):
            items.append(PromptItem(id=f"gsm8k-{idx:05d}", domain="math", prompt=row["question"], expected=row["answer"]))
    elif domain == "code":
        from datasets import load_dataset

        ds = load_dataset("google-research-datasets/mbpp", "full", split="train")
        for row in ds:
            tests = list(row.get("test_list") or [])
            setup = (row.get("test_setup_code") or "").strip()
            if setup:
                tests = [setup, *tests]
            prompt = f"{row['text']}\n\nYour code should pass tests like:\n{tests[0]}" if tests else row["text"]
            items.append(PromptItem(id=f"mbpp-{row['task_id']}", domain="code", prompt=prompt, expected=tests))
    else:
        raise ValueError("`chat` domain requires `--input path/to/prompts.jsonl`")
    return items[:limit] if limit is not None else items


# ---- distillation loop -----------------------------------------------------------------------


def process_item(
    item: PromptItem,
    call_fn: Callable[[list[dict], float], str],
    *,
    model_name: str,
    max_seq_len: int = 4096,
    max_attempts: int = 2,
    code_timeout: float = 3.0,
    on_error: Callable[[str, str], None] | None = None,
) -> tuple[dict | None, str]:
    """Run up to `max_attempts` no-think calls for one prompt, verify, and check fishgpt token caps.
    Returns `(record, "ok")` on success or `(None, reason)` on rejection."""
    sys_prompt = {
        "knowledge": KNOWLEDGE_SYSTEM,
        "math": MATH_SYSTEM,
        "code": CODE_SYSTEM,
        "chat": CHAT_SYSTEM,
    }[item.domain]

    teacher_prompt = item.prompt
    if item.domain == "knowledge" and item.context:
        teacher_prompt = (
            f"Question: {item.prompt}\n\n"
            f"Background snippet (use ONLY the facts needed to answer the Question above; "
            f"ignore any unrelated textbook exercises, numbers, or side problems in the snippet, "
            f"and write a natural self-contained answer without mentioning any snippet or reference):\n"
            f"{item.context}"
        )
    req_messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": teacher_prompt}]

    last_reason = "empty"
    for attempt in range(max_attempts):
        temp = 0.5 if attempt == 0 else 0.75
        try:
            reply = call_fn(req_messages, temp)
        except APIError as e:
            last_reason = f"api_error:HTTP{e.status}" if e.status else "api_error:URLError"
            if on_error is not None:
                on_error(item.id, str(e))
            continue
        except Exception as e:  # noqa: BLE001
            last_reason = f"api_error:{type(e).__name__}"
            if on_error is not None:
                on_error(item.id, f"{type(e).__name__}: {e}")
            continue
        if not reply or not reply.strip():
            last_reason = "empty"
            continue
        if "<think>" in reply or "</think>" in reply:
            reply = _strip_think(reply)
            if "<think>" in reply or "</think>" in reply:
                last_reason = "malformed think tags"
                continue
        if not reply.strip():
            last_reason = "empty_after_strip"
            continue

        sft_messages = [{"role": "user", "content": item.prompt}, {"role": "assistant", "content": reply}]
        try:
            rendered = render_clean(sft_messages, max_seq_len=max_seq_len)
        except BadConversation as e:
            last_reason = str(e)
            continue

        verified = False
        if item.domain == "math" and item.expected is not None:
            if not verify_math_answer(reply, str(item.expected)):
                last_reason = "wrong_math_answer"
                continue
            verified = True
        elif item.domain == "code" and isinstance(item.expected, list):
            if not verify_python_code(reply, item.expected, timeout=code_timeout):
                last_reason = "failed_unit_tests"
                continue
            verified = True
        elif item.domain == "knowledge" and isinstance(item.expected, str):
            if not verify_knowledge_answer(reply, item.expected):
                last_reason = "missed_expected_fact"
                continue
            verified = True

        return {
            "id": item.id,
            "domain": item.domain,
            "source": f"glimmer-{item.domain}",
            "mode": "no_think",
            "messages": sft_messages,
            # Also store a clean textbook-style `text` field for optional Stage 2 annealing use.
            "text": f"{item.prompt}\n\n{reply}" if item.domain == "knowledge" else None,
            "verified": verified,
            "total_tokens": int(len(rendered.ids)),
            "model": model_name,
        }, "ok"
    return None, last_reason


def _existing_ids(path: Path, *, ignore_api_errors: bool = False) -> set[str]:
    if not path.is_file():
        return set()
    ids = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if ignore_api_errors and str(row.get("reason", "")).startswith("api_error:"):
                    continue
                ids.add(str(row["id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return ids


def distill(
    items: list[PromptItem],
    out_path: Path,
    call_fn: Callable[[list[dict], float], str],
    *,
    model_name: str = "muse-glimmer-1.5",
    max_seq_len: int = 4096,
    max_attempts: int = 2,
    concurrency: int = 4,
    code_timeout: float = 3.0,
    retry_failed: bool = False,
    log: Callable[[str], None] = print,
) -> dict:
    """Resumable parallel no-think distillation runner."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path = out_path.with_suffix(".failed.jsonl")
    done_ids = _existing_ids(out_path)
    if not retry_failed:
        done_ids |= _existing_ids(failed_path, ignore_api_errors=True)
    todo = [it for it in items if it.id not in done_ids]
    log(f"distill: {len(items):,} total prompts, {len(done_ids):,} already processed, {len(todo):,} remaining")

    lock = threading.Lock()
    kept = rejected = total_toks = api_err_logged = 0
    reasons: dict[str, int] = {}
    start = time.perf_counter()

    def _on_error(item_id: str, detail: str) -> None:
        nonlocal api_err_logged
        with lock:
            if api_err_logged < 3:
                log(f"  [api_error] {item_id}: {detail}")
                api_err_logged += 1

    def _run_one(item: PromptItem):
        return item, *process_item(
            item,
            call_fn,
            model_name=model_name,
            max_seq_len=max_seq_len,
            max_attempts=max_attempts,
            code_timeout=code_timeout,
            on_error=_on_error,
        )

    with open(out_path, "a") as ok_f, open(failed_path, "a") as fail_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futures = [pool.submit(_run_one, item) for item in todo]
            for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                item, rec, reason = fut.result()
                with lock:
                    if rec is not None:
                        ok_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ok_f.flush()
                        kept += 1
                        total_toks += rec["total_tokens"]
                    else:
                        fail_f.write(json.dumps({"id": item.id, "domain": item.domain, "reason": reason}) + "\n")
                        fail_f.flush()
                        rejected += 1
                        reasons[reason] = reasons.get(reason, 0) + 1
                    if idx % 10 == 0 or idx == len(todo):
                        elapsed = max(time.perf_counter() - start, 1e-6)
                        rate = total_toks / elapsed
                        log(f"  {idx:,}/{len(todo):,} | kept {kept:,} ({kept / idx:.0%}) | "
                            f"rejected {rejected:,} | {rate:,.0f} kept tok/s")

    return {"processed": len(todo), "kept": kept, "rejected": rejected, "reasons": reasons, "kept_tokens": total_toks}


def run_check(
    base_url: str,
    model: str,
    *,
    reasoning_effort: str = "low",
    temperature: float = 0.5,
    top_p: float | None = 0.95,
    max_gen_tokens: int = 1200,
    max_seq_len: int = 4096,
    timeout: float = 300.0,
    api_key: str | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Verify server connectivity, model discovery, clean no-think output, and fishgpt tokenization."""
    log(f"Checking OpenAI-compatible server at {base_url} ...")
    try:
        selected, avail = resolve_model(base_url, model, timeout=min(timeout, 15.0), api_key=api_key)
    except APIError as e:
        log(f"FAILED: {e}")
        return 1
    if avail:
        log(f"Available models ({len(avail)}): {', '.join(avail)}")
    log(f"Selected model: {selected} (reasoning_effort={reasoning_effort})")

    probe_prompt = "A bakery makes 17 trays of 23 cookies each and sells 41 cookies. How many cookies are left?"
    messages = [{"role": "system", "content": MATH_SYSTEM}, {"role": "user", "content": probe_prompt}]
    t0 = time.perf_counter()
    try:
        reply, meta = call_chat_api_raw(
            base_url,
            selected,
            messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_gen_tokens,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
            api_key=api_key,
        )
    except APIError as e:
        log(f"FAILED probe request: {e}")
        return 1
    elapsed = time.perf_counter() - t0
    usage = meta.get("usage") or {}
    comp_toks = usage.get("completion_tokens")
    reas_toks = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    tps = f", {comp_toks / elapsed:.1f} tok/s" if comp_toks and elapsed > 0 else ""
    math_ok = verify_math_answer(reply, "#### 350")
    sft_msgs = [{"role": "user", "content": probe_prompt}, {"role": "assistant", "content": reply}]
    try:
        rendered = render_clean(sft_msgs, max_seq_len=max_seq_len)
        render_status = f"ok ({len(rendered.ids)} SmolLM tokens, no_think)"
    except BadConversation as e:
        render_status = f"REJECTED ({e})"

    log(f"Probe response in {elapsed:.1f}s (finish_reason={meta.get('finish_reason')}{tps}, internal_reasoning_tokens={reas_toks})")
    log(f"  math verifier (expected 350): {'PASS' if math_ok else 'FAIL'} (extracted={extract_math_answer(reply)!r})")
    log(f"  fishgpt render_clean: {render_status}")
    preview = reply.replace("\n", " ")
    log(f"  preview: {preview[:260]}{'...' if len(preview) > 260 else ''}")
    return 0 if (math_ok and render_status.startswith("ok")) else 1


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="distill_glimmer.py",
        description="Distill clean no-think knowledge, math, code, and chat data from local Muse Glimmer 1.5.",
    )
    p.add_argument("domain", choices=("check", "knowledge", "math", "code", "chat"))
    p.add_argument("--base-url", default=os.environ.get("GLIMMER_BASE_URL", "http://127.0.0.1:1235/v1"))
    p.add_argument("--model", default=os.environ.get("GLIMMER_MODEL", "auto"), help="Model ID or 'auto' to pick from /v1/models")
    p.add_argument("--input", type=Path, help="Optional input JSONL (required for `chat`, optional override for others)")
    p.add_argument("--out", type=Path, help="Output JSONL path (resumable; required except for `check`)")
    p.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        default=os.environ.get("GLIMMER_REASONING_EFFORT", "low"),
        help="Muse Glimmer 1.5 reasoning effort (default: low; ~2x faster than Glimmer's xhigh default)",
    )
    p.add_argument("--temperature", type=float, default=0.5, help="Base sampling temperature (retry uses +0.25)")
    p.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling top_p (<=0 omits it)")
    p.add_argument("--limit", type=int, help="Process at most N prompts (great for a 20-prompt smoke test)")
    p.add_argument("--concurrency", type=int, default=4, help="Parallel requests to Mac Studio server")
    p.add_argument("--max-attempts", type=int, default=2, help="Rejection-sampling retries per prompt")
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--max-gen-tokens", type=int, default=1200)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--retry-failed", action="store_true", help="Retry prompts previously recorded in .failed.jsonl")
    args = p.parse_args(argv)
    if args.domain != "check" and args.out is None:
        p.error(f"--out is required for `{args.domain}`")
    return args


def main(argv: list[str]) -> int:
    args = parse(argv)
    api_key = os.environ.get("GLIMMER_API_KEY")
    top_p = args.top_p if args.top_p and args.top_p > 0 else None

    if args.domain == "check":
        return run_check(
            args.base_url,
            args.model,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
            top_p=top_p,
            max_gen_tokens=args.max_gen_tokens,
            max_seq_len=args.max_seq_len,
            timeout=args.timeout,
            api_key=api_key,
        )

    try:
        model_name, avail = resolve_model(args.base_url, args.model, timeout=min(args.timeout, 15.0), api_key=api_key)
    except APIError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if avail:
        print(f"distill: auto-selected model `{model_name}` from {len(avail)} model(s) at {args.base_url}")

    items = load_prompts(args.domain, args.input, limit=args.limit)
    base_temp = args.temperature

    def call_fn(msgs: list[dict], temp: float) -> str:
        adj_temp = min(1.0, base_temp + max(0.0, temp - 0.5))
        return call_chat_api(
            args.base_url,
            model_name,
            msgs,
            temperature=adj_temp,
            top_p=top_p,
            max_tokens=args.max_gen_tokens,
            reasoning_effort=args.reasoning_effort,
            timeout=args.timeout,
            api_key=api_key,
        )

    stats = distill(
        items,
        args.out,
        call_fn,
        model_name=model_name,
        max_seq_len=args.max_seq_len,
        max_attempts=args.max_attempts,
        concurrency=args.concurrency,
        retry_failed=args.retry_failed,
    )
    print(f"done: kept {stats['kept']:,}/{stats['processed']:,} ({stats['kept_tokens']:,} tokens); rejected={stats['reasons']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
