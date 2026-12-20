"""Tests for scripts/distill_glimmer.py (Muse Glimmer 1.5 no-think knowledge/math/code distillation)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import distill_glimmer as dg  # noqa: E402


@pytest.mark.parametrize("reply, expected, ok", [
    ("Step 1: 3 * 14 = 42.\nSo the answer is \\boxed{42}.", "Step...\n#### 42", True),
    ("Half of 3 is \\boxed{\\frac{3}{2}}", "1.5", True),
    ("Total cost is \\boxed{$1,250.00}.", "#### 1250", True),
    ("As a percentage: \\boxed{25%}", "0.25", True),
    ("Answer is \\boxed{41}", "#### 42", False),
    ("<think>42 is hidden</think>\nNo number here.", "42", False),
])
def test_verify_math_answer(reply, expected, ok):
    assert dg.verify_math_answer(reply, expected) is ok


def test_verify_knowledge_answer():
    assert dg.verify_knowledge_answer("Photosynthesis uses chlorophyll to capture sunlight.", "chlorophyll") is True
    assert dg.verify_knowledge_answer("Plants grow in soil.", "chlorophyll") is False


def test_verify_python_code_pass_fail_and_timeout():
    good = "Add the two inputs:\n```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    slow = "```python\ndef add(a, b):\n    while True: pass\n```"
    tests = ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]
    assert dg.verify_python_code(good, tests, timeout=2.0) is True
    assert dg.verify_python_code(bad, tests, timeout=2.0) is False
    assert dg.verify_python_code(slow, tests, timeout=0.3) is False
    assert dg.verify_python_code("def add(a,b): return a+b", tests) is False


def test_call_chat_api_requests_no_think_and_strips_stray_think(monkeypatch):
    seen_payload = {}

    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": "<think>internal</think>\n4 is the answer.", "reasoning_content": "ignored"}}]
            }).encode()

    def fake_urlopen(req, timeout=None):
        seen_payload.update(json.loads(req.data.decode()))
        return FakeResp()

    monkeypatch.setattr(dg.urllib.request, "urlopen", fake_urlopen)
    out = dg.call_chat_api("http://127.0.0.1:8080/v1", "muse-glimmer-1.5", [{"role": "user", "content": "2+2?"}])
    assert seen_payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert out == "4 is the answer." and "<think>" not in out


def test_distill_knowledge_math_code_and_resume(tmp_path):
    items = [
        dg.PromptItem("k1", "knowledge", "What pigment captures light in plants?", expected="chlorophyll", context="Chlorophyll absorbs red and blue light."),
        dg.PromptItem("k2", "knowledge", "Missed fact test", expected="mitochondria"),
        dg.PromptItem("m1", "math", "What is 6 * 7?", expected="#### 42"),
        dg.PromptItem("c1", "code", "Write double(x)", expected=["assert double(3) == 6"]),
    ]
    attempts = {"k1": 0, "k2": 0, "m1": 0, "c1": 0}

    def fake_call(msgs, temp):
        user = msgs[-1]["content"]
        if "pigment" in user:
            attempts["k1"] += 1
            return "<think>stray</think>\nChlorophyll is the green pigment that captures sunlight for photosynthesis."
        if "Missed fact" in user:
            attempts["k2"] += 1
            return "Cells have many parts."
        if "6 * 7" in user:
            attempts["m1"] += 1
            return "6 * 7 = 41. \\boxed{41}" if attempts["m1"] == 1 else "6 × 7 = 42.\n\\boxed{42}"
        attempts["c1"] += 1
        return "Multiply the number by 2:\n```python\ndef double(x):\n    return x * 2\n```"

    out = tmp_path / "glimmer.jsonl"
    stats = dg.distill(items, out, fake_call, max_attempts=2, concurrency=2, log=lambda *a: None)
    assert stats["kept"] == 3 and stats["rejected"] == 1
    assert stats["reasons"] == {"missed_expected_fact": 1}
    saved = {r["id"]: r for r in (json.loads(line) for line in out.read_text().splitlines())}
    assert set(saved) == {"k1", "m1", "c1"}
    assert all(r["mode"] == "no_think" and r["verified"] for r in saved.values())
    assert "<think>" not in saved["k1"]["messages"][1]["content"]
    assert saved["k1"]["text"].startswith("What pigment captures light in plants?")

    # Rerunning skips every already-processed ID (both kept and failed).
    calls_before = dict(attempts)
    stats2 = dg.distill(items, out, fake_call, max_attempts=2, concurrency=2, log=lambda *a: None)
    assert stats2["processed"] == 0 and attempts == calls_before


def test_call_chat_api_sends_reasoning_effort_and_resolves_glimmer_1_5(monkeypatch):
    seen = {}

    class FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "42"}}]}).encode()

    def fake_urlopen(req, timeout=None):
        seen.update(json.loads(req.data.decode()))
        return FakeResp()

    monkeypatch.setattr(dg.urllib.request, "urlopen", fake_urlopen)
    out = dg.call_chat_api("http://127.0.0.1:1235/v1", "meta/muse-glimmer-1.5", [{"role": "user", "content": "hi"}], top_p=0.95)
    assert out == "42"
    assert seen["reasoning_effort"] == "low"
    assert seen["top_p"] == 0.95
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}

    monkeypatch.setattr(dg, "_http_json", lambda url, **kw: {"data": [
        {"id": "text-embedding-nomic"},
        {"id": "meta/muse-glimmer-1.0"},
        {"id": "meta/muse-glimmer-1.5"},
    ]})
    selected, avail = dg.resolve_model("http://127.0.0.1:1235/v1", "auto")
    assert selected == "meta/muse-glimmer-1.5" and len(avail) == 3


def test_distill_retries_transient_api_errors_on_resume(tmp_path):
    items = [dg.PromptItem("m1", "math", "What is 2 + 2?", expected="#### 4")]
    out = tmp_path / "glimmer.jsonl"

    def down(msgs, temp):
        raise dg.APIError("Cannot reach server")

    stats1 = dg.distill(items, out, down, max_attempts=1, concurrency=1, log=lambda *a: None)
    assert stats1["rejected"] == 1 and stats1["reasons"] == {"api_error:URLError": 1}

    stats2 = dg.distill(items, out, lambda msgs, temp: "2 + 2 = \\boxed{4}", max_attempts=1, concurrency=1, log=lambda *a: None)
    assert stats2["processed"] == 1 and stats2["kept"] == 1
