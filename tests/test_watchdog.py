"""Unit tests for scripts/g4_watchdog.py (headless Colab G4 watchdog for Antigravity Remote Agents)."""

import base64
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tarfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("g4_watchdog", REPO_ROOT / "scripts" / "g4_watchdog.py")
wd = importlib.util.module_from_spec(_SPEC)
sys.modules["g4_watchdog"] = wd
_SPEC.loader.exec_module(wd)

LocalStore = wd._load_hub_module(REPO_ROOT).LocalStore


class FakeColab:
    """In-memory mock of ColabClient for deterministic watchdog decision-tree tests."""

    def __init__(self, *, balance=700.0, rate=9.5, assignments=None, probes=None, new_ok=True, new_msg="READY",
                 launch_alive=True, exec_fails=None):
        self.session_name = "fishgpt-g4"
        self.balance = balance
        self.rate = rate
        self.assignments = list(assignments or [])
        self.probes = dict(probes or {})  # endpoint -> probe dict (or list of probe dicts)
        self.new_ok = new_ok
        self.new_msg = new_msg
        self.launch_alive = launch_alive
        self.exec_fails = set(exec_fails or ())
        self.adopted = []
        self.stopped = []
        self.uploaded = []
        self.new_calls = 0
        self.launch_calls = 0
        self.bootstrap_calls = 0
        self.current_ep = None

    def usage(self):
        return self.balance, self.rate, len(self.assignments)

    def list_assignments(self, accelerator=None):
        items = list(self.assignments)
        if accelerator:
            items = [a for a in items if a.accelerator.upper() == accelerator.upper()]
        return items

    def adopt(self, endpoint):
        self.adopted.append(endpoint)
        self.current_ep = endpoint

    def new_gpu(self, gpu="G4"):
        self.new_calls += 1
        if self.new_ok:
            ep = f"m-s-new-{self.new_calls}"
            self.current_ep = ep
            self.assignments.append(wd.G4Assignment(ep, gpu, "GPU", "STANDARD"))
        return self.new_ok, self.new_msg

    def stop(self, session_or_endpoint):
        self.stopped.append(session_or_endpoint)
        self.assignments = [a for a in self.assignments if a.endpoint != session_or_endpoint]
        return True

    def upload(self, local_path, remote_path):
        self.uploaded.append(remote_path)

    def exec_script(self, python_code, timeout=90.0):
        if self.current_ep in self.exec_fails:
            return 1, "", "connection reset / kernel dead"
        if "WATCHDOG_PROBE_JSON:" in python_code:
            val = self.probes.get(self.current_ep)
            if isinstance(val, list):
                val = val.pop(0) if len(val) > 1 else val[0]
            if val is None:
                val = {"marker": None, "pid_alive": False, "log_tail": ""}
            return 0, "WATCHDOG_PROBE_JSON:" + json.dumps(val), ""
        if "BOOTSTRAP_OK" in python_code:
            self.bootstrap_calls += 1
            return 0, "BOOTSTRAP_OK\n", ""
        if "LAUNCHED_PID=" in python_code:
            self.launch_calls += 1
            return 0, f"LAUNCHED_PID={1000 + self.launch_calls} ALIVE={self.launch_alive}\n", ""
        if "gpu_check.py" in python_code:
            return 0, "Check 7: PASS\nCheck 8: PASS\nCheck 9: PASS\nfish_l mb=16: 120,000 tokens/s\n", ""
        return 0, "OK\n", ""


def make_cfg(tmp_path, **overrides):
    base = dict(
        run="stage1-fish_l",
        stage="pretrain",
        model="fish_l",
        data_prefix="pretrain",
        gpu="G4",
        min_cu=15.0,
        stall_minutes=20.0,
        compile_grace_minutes=12.0,
        max_vm_restarts=2,
        max_consecutive_crashes=3,
        hf_repo="Thomasche/fishgpt-data",
        hf_token="hf_secret_token_12345",
        train_args=("--seq-len", "2048", "--micro-batch", "16"),
        repo_root=REPO_ROOT,
    )
    base.update(overrides)
    return wd.TickConfig(**base)


def test_parsers_and_redaction():
    bal, rate, active = wd.parse_usage_output("Current balance: 715.66 compute units\nUsage rate: 9.50/hr\nActive assignments: 2\n")
    assert (bal, rate, active) == (715.66, 9.5, 2)

    step = wd.parse_latest_step(
        "step 10/30,000 | loss 3.4567 | lr 2.00e-03 | grad 1.12 | 95,000 tok/s | 0.01B tokens\n"
        "step 1,250/30,000 | loss 2.1234 | lr 2.00e-03 | grad 0.85 | 142,300 tok/s | 0.65B tokens\n"
    )
    assert step == {"step": 1250, "total_steps": 30000, "loss": 2.1234, "tok_s": 142300}

    assert wd.classify_error_tail("Stopped: the GPU ran out of memory with --micro-batch 32") is not None
    assert wd.classify_error_tail("Stopped: --init-from foo holds a different model: hidden_size") is not None
    assert wd.classify_error_tail("RuntimeError: transient connection reset by peer") is None
    assert wd.is_capacity_error("[colab] Allocation refused (precondition failed). temporary usage or capacity limit")
    assert wd.redact("err with hf_secret_token_12345 inside", "hf_secret_token_12345") == "err with *** inside"


def test_ensure_adc_from_env_writes_0600_authorized_user(tmp_path, monkeypatch):
    payload = {"client_id": "cid", "client_secret": "csec", "refresh_token": "rtok"}
    b64 = base64.b64encode(json.dumps(payload).encode()).decode()
    monkeypatch.setenv("COLAB_ADC_JSON_B64", b64)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    dest = tmp_path / "gcloud" / "adc.json"
    got = wd.ensure_adc_from_env(dest)
    assert got == dest and dest.is_file()
    saved = json.loads(dest.read_text())
    assert saved["type"] == "authorized_user" and saved["refresh_token"] == "rtok"
    assert (dest.stat().st_mode & 0o777) == 0o600


def test_build_repo_tarball_includes_code_and_excludes_weights_and_git():
    raw = wd.build_repo_tarball(REPO_ROOT)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        names = set(tar.getnames())
    assert {"train.py", "gpu_check.py", "requirements.txt", "fishgpt/model.py"} <= names
    assert not any(n.startswith((".git", ".venv", "runs")) or n.endswith(".pt") for n in names)


def test_tick_done_stops_matching_g4_and_spares_other_runs(tmp_path):
    store = LocalStore(tmp_path / "hf")
    f = tmp_path / "final.pt"
    f.write_bytes(b"done")
    store.upload(f, "runs/stage1-fish_l/final.pt")

    colab = FakeColab(
        assignments=[
            wd.G4Assignment("ep-ours", "G4", "GPU", "STANDARD"),
            wd.G4Assignment("ep-other", "G4", "GPU", "STANDARD"),
            wd.G4Assignment("ep-cpu", "NONE", "DEFAULT", "STANDARD"),
        ],
        probes={
            "ep-ours": {"marker": "stage1-fish_l", "pid_alive": False},
            "ep-other": {"marker": "some-other-run", "pid_alive": True},
        },
    )
    status, code = wd.run_tick(make_cfg(tmp_path), colab, store, log=lambda *_: None)
    assert (status, code) == ("DONE", 0)
    assert colab.stopped == ["ep-ours"]


def test_tick_low_cu_blocks_new_allocation(tmp_path):
    store = LocalStore(tmp_path / "hf")
    colab = FakeColab(balance=8.5)
    status, code = wd.run_tick(make_cfg(tmp_path, min_cu=15.0), colab, store, log=lambda *_: None)
    assert (status, code) == ("LOW_CU", 0)
    assert colab.new_calls == 0


def test_tick_g4_unavailable_retries_cleanly(tmp_path):
    store = LocalStore(tmp_path / "hf")
    colab = FakeColab(new_ok=False, new_msg="[colab] Allocation refused (precondition failed). capacity limit")
    status, code = wd.run_tick(make_cfg(tmp_path), colab, store, log=lambda *_: None)
    assert (status, code) == ("G4_UNAVAILABLE", 0)
    assert colab.new_calls == 1 and colab.stopped == []


def test_tick_acquires_bootstraps_and_launches_fresh_g4(tmp_path):
    store = LocalStore(tmp_path / "hf")
    colab = FakeColab(new_ok=True)
    status, code = wd.run_tick(make_cfg(tmp_path), colab, store, log=lambda *_: None)
    assert (status, code) == ("ACQUIRED_AND_LAUNCHED", 0)
    assert colab.new_calls == 1 and colab.bootstrap_calls == 1 and colab.launch_calls == 1
    assert "/content/fishgpt_bundle.tar.gz" in colab.uploaded and "/content/.fishgpt_env" in colab.uploaded


def test_tick_healthy_and_compile_grace_do_not_restart(tmp_path):
    store = LocalStore(tmp_path / "hf")
    # Case 1: Active GPU + fresh log
    colab = FakeColab(
        assignments=[wd.G4Assignment("ep-1", "G4", "GPU", "STANDARD")],
        probes={"ep-1": {
            "marker": "stage1-fish_l", "pid": 42, "pid_alive": True, "launch_age_s": 3600,
            "log_age_s": 40, "gpu_util": 98.0, "gpu_mem_used_mb": 42000, "gpu_mem_total_mb": 98000,
            "log_tail": "step 500/30,000 | loss 2.3456 | lr 2.00e-03 | grad 0.80 | 140,000 tok/s",
        }},
    )
    status, code = wd.run_tick(make_cfg(tmp_path), colab, store, log=lambda *_: None)
    assert (status, code) == ("HEALTHY", 0) and colab.adopted == ["ep-1"] and colab.launch_calls == 0

    # Case 2: Inside compile grace period (0% GPU and old log while torch.compile runs) -> still HEALTHY!
    colab2 = FakeColab(
        assignments=[wd.G4Assignment("ep-1", "G4", "GPU", "STANDARD")],
        probes={"ep-1": {
            "marker": "stage1-fish_l", "pid": 42, "pid_alive": True, "launch_age_s": 180,
            "log_age_s": 180, "gpu_util": 0.0, "log_tail": "compiling the loss...",
        }},
    )
    status2, code2 = wd.run_tick(make_cfg(tmp_path, compile_grace_minutes=12.0), colab2, store, log=lambda *_: None)
    assert (status2, code2) == ("HEALTHY", 0) and colab2.launch_calls == 0


def test_tick_stall_restarts_then_recycles_vm(tmp_path):
    store = LocalStore(tmp_path / "hf")
    # First stall -> restarts on same VM
    colab = FakeColab(
        assignments=[wd.G4Assignment("ep-1", "G4", "GPU", "STANDARD")],
        probes={"ep-1": {
            "marker": "stage1-fish_l", "pid": 42, "pid_alive": True, "launch_age_s": 3600,
            "log_age_s": 1500, "gpu_util": 0.0, "restarts": {"consecutive": 0, "last_step": 100, "vm_restarts": 0},
            "log_tail": "step 100/30,000 | loss 2.9000 | lr 2.00e-03 | grad 0.9 | 120,000 tok/s",
        }},
    )
    status, code = wd.run_tick(make_cfg(tmp_path, max_vm_restarts=2), colab, store, log=lambda *_: None)
    assert (status, code) == ("RESTARTED_STALL", 0) and colab.launch_calls == 1 and colab.stopped == []

    # Already restarted max_vm_restarts times -> stops bad VM and acquires a fresh G4!
    colab2 = FakeColab(
        assignments=[wd.G4Assignment("ep-bad", "G4", "GPU", "STANDARD")],
        probes={"ep-bad": {
            "marker": "stage1-fish_l", "pid": 42, "pid_alive": True, "launch_age_s": 3600,
            "log_age_s": 1500, "gpu_util": 0.0, "restarts": {"consecutive": 1, "last_step": 100, "vm_restarts": 2},
            "log_tail": "step 100/30,000 | loss 2.9000 | lr 2.00e-03 | grad 0.9 | 120,000 tok/s",
        }},
    )
    status2, code2 = wd.run_tick(make_cfg(tmp_path, max_vm_restarts=2), colab2, store, log=lambda *_: None)
    assert (status2, code2) == ("ACQUIRED_AND_LAUNCHED", 0)
    assert colab2.stopped == ["ep-bad"] and colab2.new_calls == 1


def test_tick_fatal_error_stops_g4_immediately(tmp_path):
    store = LocalStore(tmp_path / "hf")
    colab = FakeColab(
        assignments=[wd.G4Assignment("ep-oom", "G4", "GPU", "STANDARD")],
        probes={"ep-oom": {
            "marker": "stage1-fish_l", "pid": 42, "pid_alive": False, "launch_age_s": 300,
            "log_tail": "Stopped: the GPU ran out of memory with --micro-batch 32 (token hf_secret_token_12345)",
        }},
    )
    logs = []
    status, code = wd.run_tick(make_cfg(tmp_path), colab, store, log=logs.append)
    assert (status, code) == ("FATAL_STOPPED", 1)
    assert colab.stopped == ["ep-oom"]
    assert not any("hf_secret_token_12345" in line for line in logs)


def test_tick_consecutive_crashes_without_progress_stop_g4(tmp_path):
    store = LocalStore(tmp_path / "hf")
    colab = FakeColab(
        assignments=[wd.G4Assignment("ep-loop", "G4", "GPU", "STANDARD")],
        probes={"ep-loop": {
            "marker": "stage1-fish_l", "pid": 42, "pid_alive": False, "launch_age_s": 300,
            "restarts": {"consecutive": 2, "last_step": 50, "vm_restarts": 0},
            "metrics_step": 50,
            "log_tail": "Segmentation fault (core dumped)",
        }},
    )
    status, code = wd.run_tick(make_cfg(tmp_path, max_consecutive_crashes=3), colab, store, log=lambda *_: None)
    assert (status, code) == ("FATAL_STOPPED", 1) and colab.stopped == ["ep-loop"]


def test_tick_transient_exit_restarts_and_unresponsive_vm_recycles(tmp_path):
    store = LocalStore(tmp_path / "hf")
    colab = FakeColab(
        assignments=[wd.G4Assignment("ep-blip", "G4", "GPU", "STANDARD")],
        probes={"ep-blip": {
            "marker": "stage1-fish_l", "pid": 42, "pid_alive": False, "launch_age_s": 1200,
            "repo_ready": True, "restarts": {"consecutive": 0, "last_step": 100, "vm_restarts": 0},
            "metrics_step": 250,
            "log_tail": "HubError: 502 Bad Gateway",
        }},
    )
    status, code = wd.run_tick(make_cfg(tmp_path), colab, store, log=lambda *_: None)
    assert (status, code) == ("RESTARTED", 0) and colab.launch_calls == 1 and colab.stopped == []

    # Unresponsive zombie VM -> stopped and replaced
    colab2 = FakeColab(
        assignments=[wd.G4Assignment("ep-zombie", "G4", "GPU", "STANDARD")],
        exec_fails={"ep-zombie"},
    )
    status2, code2 = wd.run_tick(make_cfg(tmp_path), colab2, store, log=lambda *_: None)
    assert (status2, code2) == ("ACQUIRED_AND_LAUNCHED", 0) and colab2.stopped == ["ep-zombie"]


def test_tick_spares_foreign_busy_g4(tmp_path):
    store = LocalStore(tmp_path / "hf")
    colab = FakeColab(
        assignments=[wd.G4Assignment("ep-foreign", "G4", "GPU", "STANDARD")],
        probes={"ep-foreign": {"marker": None, "pid_alive": False, "foreign_gpu_busy": True}},
        new_ok=False,
        new_msg="Allocation refused (precondition failed)",
    )
    status, code = wd.run_tick(make_cfg(tmp_path), colab, store, log=lambda *_: None)
    assert (status, code) == ("G4_UNAVAILABLE", 0) and colab.stopped == []


def test_probe_uploads_report_and_always_stops_vm(tmp_path):
    store = LocalStore(tmp_path / "hf")
    colab = FakeColab(new_ok=True)
    status, code = wd.run_probe(make_cfg(tmp_path, run="g4-probe"), colab, store, log=lambda *_: None)
    assert (status, code) == ("PROBE_DONE", 0)
    assert store.exists("runs/g4-probe/g4-probe-report.txt")
    assert colab.stopped == ["fishgpt-g4"]

    # Second call short-circuits without allocating a GPU
    colab2 = FakeColab(new_ok=True)
    status2, code2 = wd.run_probe(make_cfg(tmp_path, run="g4-probe"), colab2, store, log=lambda *_: None)
    assert (status2, code2) == ("PROBE_DONE", 0) and colab2.new_calls == 0


def test_colab_python_ignores_pyenv_bash_shim(tmp_path, monkeypatch):
    shim = tmp_path / "colab"
    shim.write_text("#!/usr/bin/env bash\nexec pyenv exec colab \"$@\"\n")
    monkeypatch.setattr(wd.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(wd.shutil, "which", lambda name: str(shim) if name == "colab" else None)
    assert wd._colab_python() == sys.executable


def test_parse_args_strips_hf_repo_whitespace(monkeypatch):
    monkeypatch.setenv("FISHGPT_DATA_REPO", "\tThomasche/fishgpt-data \n")
    args = wd.parse_args(["status", "--run", "stage1-fish_l"])
    assert args.hf_repo == "Thomasche/fishgpt-data"


def test_timeout_counts_as_capacity_error():
    assert wd.is_capacity_error("[colab] Allocation request for G4 timed out.")


