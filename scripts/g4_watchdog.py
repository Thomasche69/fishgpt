#!/usr/bin/env python3
"""Headless Colab G4 watchdog for fishgpt (designed for Antigravity Remote Agents).

Subcommands:
  mint-auth  One-time interactive OAuth flow (no gcloud needed) that prints a base64 ADC JSON
             for Remote Agent Environment Variables (COLAB_ADC_JSON_B64).
  status     Read-only report of active Colab sessions, CU balance, and HF run progress.
  probe      Acquire a G4 (retrying next tick if busy), run gpu_check.py 7 8 9 & g4, upload
             report to HF (runs/<run>/g4-probe-report.txt), and immediately stop the G4 VM.
  tick       Idempotent watchdog check for a training run (call every ~15 min from a Remote
             Agent Scheduled Automation):
               - Stops G4 and exits DONE if runs/<run>/final.pt is on HF.
               - Enforces --min-cu balance floor before allocating a new G4.
               - Re-adopts an already-running G4 VM even from a fresh container via Colab's
                 server-side list_assignments() API (zero secrets stored on HF).
               - Runs a 5-second kernel health check (which also resets Colab's idle timer).
               - Detects stalls (past compile grace + stale log + GPU util < 5%) and recovers.
               - Stops the G4 immediately on fatal errors (OOM, NaN grad, config mismatch, or
                 repeated crashes with zero step progress) so it never burns CU in a loop.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_HF_REPO = "Thomasche/fishgpt-data"
DEFAULT_SESSION = "fishgpt-g4"
ADC_DEFAULT_PATH = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"

# Files/directories shipped to the Colab G4 VM in the ~150 KB code tarball (never needs GITHUB_TOKEN).
BUNDLE_PATHS = (
    "fishgpt",
    "scripts",
    "train.py",
    "gpu_check.py",
    "prepare_data.py",
    "pilot_report.py",
    "check_env.py",
    "requirements.txt",
)

FATAL_PATTERNS = (
    re.compile(r"ran out of memory", re.IGNORECASE),
    re.compile(r"OutOfMemoryError", re.IGNORECASE),
    re.compile(r"holds a different model", re.IGNORECASE),
    re.compile(r"isn't a whole number", re.IGNORECASE),
    re.compile(r"Stopped: .*gradient", re.IGNORECASE),
    re.compile(r"FloatingPointError", re.IGNORECASE),
    re.compile(r"3 checkpoint uploads in a row failed", re.IGNORECASE),
    re.compile(r"isn't on the mirror", re.IGNORECASE),
    re.compile(r"\b(?:SyntaxError|IndentationError|ImportError|ModuleNotFoundError|ValueError|TypeError|AssertionError)\b"),
)

CAPACITY_PATTERNS = (
    re.compile(r"Allocation refused", re.IGNORECASE),
    re.compile(r"precondition failed", re.IGNORECASE),
    re.compile(r"HTTP 50[234]", re.IGNORECASE),
    re.compile(r"capacity", re.IGNORECASE),
    re.compile(r"temporarily unavailable", re.IGNORECASE),
    re.compile(r"usage or capacity limit", re.IGNORECASE),
    re.compile(r"timed out", re.IGNORECASE),
)

STEP_RE = re.compile(r"step\s+([\d,]+)/([\d,]+)\s*\|\s*loss\s+([0-9.]+).*?\|\s*([\d,]+)\s*tok/s")


def redact(text: str, *secrets: str | None) -> str:
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "***")
    return text


def ensure_adc_from_env(adc_path: Path = ADC_DEFAULT_PATH) -> Path | None:
    """Restore ADC JSON from COLAB_ADC_JSON_B64 if set and missing/empty on disk."""
    env_b64 = os.environ.get("COLAB_ADC_JSON_B64", "").strip()
    if env_b64:
        raw = base64.b64decode(env_b64)
        data = json.loads(raw)
        if "type" not in data:
            data["type"] = "authorized_user"
        adc_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(adc_path.parent, 0o700)
        except OSError:
            pass
        fd = os.open(str(adc_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS", str(adc_path))
        return adc_path
    gac = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if gac and Path(gac).is_file():
        return Path(gac)
    if adc_path.is_file():
        return adc_path
    return None


def resolve_auth_mode(requested: str | None, adc_path: Path = ADC_DEFAULT_PATH) -> str:
    if requested in ("adc", "oauth2"):
        return requested
    return "adc" if ensure_adc_from_env(adc_path) is not None else "oauth2"


def parse_usage_output(text: str) -> tuple[float | None, float | None, int | None]:
    """Parse `colab usage` stdout -> (balance_cu, rate_per_hr, active_assignments)."""
    bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", text)
    rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", text)
    active = re.search(r"Active assignments:\s*(\d+)", text)
    return (
        float(bal.group(1)) if bal else None,
        float(rate.group(1)) if rate else None,
        int(active.group(1)) if active else None,
    )


def parse_latest_step(log_tail: str) -> dict[str, Any]:
    """Extract the most recent step/loss/tok_s line from train.py output."""
    matches = list(STEP_RE.finditer(log_tail))
    if not matches:
        return {}
    m = matches[-1]
    return {
        "step": int(m.group(1).replace(",", "")),
        "total_steps": int(m.group(2).replace(",", "")),
        "loss": float(m.group(3)),
        "tok_s": int(m.group(4).replace(",", "")),
    }


def classify_error_tail(log_tail: str) -> str | None:
    """Return a short reason if log_tail shows a non-transient fatal error, else None."""
    for pat in FATAL_PATTERNS:
        m = pat.search(log_tail)
        if m:
            return m.group(0)
    return None


def is_capacity_error(text: str) -> bool:
    return any(p.search(text) for p in CAPACITY_PATTERNS)


def build_repo_tarball(repo_root: Path = REPO_ROOT) -> bytes:
    """Pack tracked source files into an in-memory .tar.gz (~150 KB), excluding caches/weights/git."""
    buf = io.BytesIO()
    skip_dirs = {"__pycache__", ".git", ".venv", "runs", "work", ".pytest_cache", "node_modules"}
    skip_suffixes = {".pt", ".bin", ".pyc", ".pyo", ".png", ".jpg", ".tar.gz", ".jsonl"}
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in BUNDLE_PATHS:
            target = repo_root / rel
            if not target.exists():
                continue
            if target.is_file():
                tar.add(target, arcname=rel)
            else:
                for p in sorted(target.rglob("*")):
                    if any(part in skip_dirs for part in p.parts):
                        continue
                    if p.is_file() and p.suffix not in skip_suffixes:
                        tar.add(p, arcname=str(p.relative_to(repo_root)))
    return buf.getvalue()


def _load_hub_module(repo_root: Path = REPO_ROOT):
    """Load fishgpt/data/hub.py directly without importing fishgpt/__init__.py (avoids requiring torch)."""
    mod_name = "_fishgpt_watchdog_hub"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, repo_root / "fishgpt" / "data" / "hub.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not locate fishgpt/data/hub.py under {repo_root}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _colab_python() -> str:
    """Find the Python interpreter that has `colab_cli` installed (handles uv tool & pyenv installs)."""
    if importlib.util.find_spec("colab_cli") is not None:
        return sys.executable
    colab_bin = shutil.which("colab")
    if colab_bin:
        try:
            first = Path(colab_bin).read_text(errors="ignore").splitlines()[0]
            if first.startswith("#!"):
                parts = first[2:].strip().split()
                if parts:
                    candidate = parts[0]
                    if Path(candidate).name == "env" and len(parts) >= 2 and Path(parts[1]).name.startswith("python"):
                        resolved = shutil.which(parts[1])
                        if resolved:
                            return resolved
                    elif Path(candidate).name.startswith("python") and Path(candidate).exists():
                        return candidate
        except OSError:
            pass
    return sys.executable


# ---- Colab CLI wrapper (injectable for unit tests) ------------------------------------------


@dataclass
class G4Assignment:
    endpoint: str
    accelerator: str
    variant: str
    machine_shape: str


class ColabClient:
    """Thin wrapper over `google-colab-cli` using an isolated state file & headless ADC auth."""

    def __init__(self, auth: str, config_path: Path, session_name: str = DEFAULT_SESSION):
        self.auth = auth
        self.config_path = Path(config_path)
        self.session_name = session_name
        self.colab_bin = shutil.which("colab") or "colab"

    def _base_cmd(self) -> list[str]:
        return [self.colab_bin, f"--auth={self.auth}", "--config", str(self.config_path)]

    def _run(
        self, args: list[str], timeout: float = 120.0, env_extra: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        if env_extra:
            for k, v in env_extra.items():
                env.setdefault(k, v)
        return subprocess.run(
            [*self._base_cmd(), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )

    def usage(self) -> tuple[float | None, float | None, int | None]:
        res = self._run(["usage"], timeout=45.0)
        if res.returncode != 0:
            return None, None, None
        return parse_usage_output(res.stdout + "\n" + res.stderr)

    def list_assignments(self, accelerator: str | None = None) -> list[G4Assignment]:
        """Query server-side assignments via colab_cli's API (works even with empty sessions.json)."""
        py = _colab_python()
        script = (
            "import json, sys\n"
            "from colab_cli.auth import AuthProvider\n"
            "from colab_cli.common import State\n"
            "st = State()\n"
            "st.auth_provider = AuthProvider(sys.argv[1])\n"
            "st.config_path = sys.argv[2]\n"
            "out = []\n"
            "for a in st.client.list_assignments():\n"
            "    out.append({'endpoint': a.endpoint, 'accelerator': a.accelerator.value, "
            "'variant': a.variant.name, 'machine_shape': a.machine_shape.name})\n"
            "print(json.dumps(out))\n"
        )
        res = subprocess.run(
            [py, "-c", script, self.auth, str(self.config_path)],
            capture_output=True,
            text=True,
            timeout=45.0,
            env=os.environ.copy(),
        )
        if res.returncode != 0:
            raise RuntimeError(f"colab list_assignments failed: {(res.stderr or res.stdout).strip()[:400]}")
        rows = json.loads(res.stdout.strip() or "[]")
        items = [G4Assignment(**r) for r in rows]
        if accelerator:
            items = [a for a in items if a.accelerator.upper() == accelerator.upper()]
        return items

    def adopt(self, endpoint: str) -> None:
        """Populate local StateStore for an existing server-side assignment so exec/upload work."""
        py = _colab_python()
        script = (
            "import sys\n"
            "from colab_cli.auth import AuthProvider\n"
            "from colab_cli.common import State\n"
            "from colab_cli.state import SessionState\n"
            "auth, cfg, name, ep = sys.argv[1:5]\n"
            "st = State()\n"
            "st.auth_provider = AuthProvider(auth)\n"
            "st.config_path = cfg\n"
            "matches = [a for a in st.client.list_assignments() if a.endpoint == ep]\n"
            "if not matches:\n"
            "    raise SystemExit(f'endpoint {ep} no longer active')\n"
            "a = matches[0]\n"
            "st.store.add(SessionState(\n"
            "    name=name, token=a.runtime_proxy_info.token, url=a.runtime_proxy_info.url,\n"
            "    endpoint=a.endpoint, token_expires_at=a.runtime_proxy_info.expires_at(),\n"
            "    variant=a.variant.name, accelerator=a.accelerator.value, machine_shape=a.machine_shape.name,\n"
            "))\n"
        )
        res = subprocess.run(
            [py, "-c", script, self.auth, str(self.config_path), self.session_name, endpoint],
            capture_output=True,
            text=True,
            timeout=45.0,
            env=os.environ.copy(),
        )
        if res.returncode != 0:
            raise RuntimeError(f"colab adopt failed: {(res.stderr or res.stdout).strip()[:400]}")

    def new_gpu(self, gpu: str = "G4") -> tuple[bool, str]:
        """Allocate a new GPU runtime. Returns (ok, combined_output)."""
        try:
            before_eps = {a.endpoint for a in self.list_assignments(accelerator=gpu)}
        except Exception:
            before_eps = set()
        # Keep colab_cli's internal retry loop well inside our subprocess deadline so
        # HTTP 502/503/504 and ReadTimeout surface cleanly instead of hitting TimeoutExpired.
        assign_env = {
            "COLAB_CLI_ASSIGN_RETRIES": "1",
            "COLAB_CLI_RETRY_BACKOFF": "5",
            "COLAB_CLI_REQUEST_TIMEOUT": "90",
        }
        try:
            res = self._run(
                ["new", "-s", self.session_name, "--gpu", gpu],
                timeout=210.0,
                env_extra=assign_env,
            )
            combined = (res.stdout + "\n" + res.stderr).strip()
            return res.returncode == 0, combined
        except subprocess.TimeoutExpired:
            try:
                after = [a for a in self.list_assignments(accelerator=gpu) if a.endpoint not in before_eps]
                if after:
                    self.adopt(after[0].endpoint)
                    return True, f"Adopted {after[0].endpoint} after CLI timeout"
            except Exception:
                pass
            return False, f"Allocation request for {gpu} timed out after 210s"

    def stop(self, session_or_endpoint: str) -> bool:
        res = self._run(["stop", "-s", session_or_endpoint], timeout=60.0)
        return res.returncode == 0

    def upload(self, local_path: Path, remote_path: str) -> None:
        res = self._run(["upload", "-s", self.session_name, str(local_path), remote_path], timeout=120.0)
        if res.returncode != 0:
            raise RuntimeError(f"colab upload {remote_path} failed: {(res.stderr or res.stdout).strip()[:400]}")

    def exec_script(self, python_code: str, timeout: float = 90.0) -> tuple[int, str, str]:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
            tmp.write(python_code)
            tmp_path = Path(tmp.name)
        try:
            res = self._run(
                ["exec", "-s", self.session_name, "--timeout", str(timeout), "-f", str(tmp_path)],
                timeout=max(timeout + 30.0, 90.0),
            )
            return res.returncode, res.stdout, res.stderr
        finally:
            tmp_path.unlink(missing_ok=True)


# ---- Remote VM scripts (executed inside the Colab G4 kernel) --------------------------------


REMOTE_PROBE_SCRIPT = r"""
import json, os, pathlib, subprocess, time

now = time.time()
out = {
    "marker": None,
    "pid": None,
    "pid_alive": False,
    "launch_age_s": None,
    "log_exists": False,
    "log_age_s": None,
    "log_size": 0,
    "log_tail": "",
    "metrics_step": -1,
    "repo_ready": pathlib.Path("/content/fishgpt/train.py").is_file(),
    "restarts": {"consecutive": 0, "last_step": -1, "vm_restarts": 0},
    "gpu_util": None,
    "gpu_mem_used_mb": None,
    "gpu_mem_total_mb": None,
    "gpu_name": None,
    "foreign_gpu_busy": False,
}

marker_p = pathlib.Path("/content/.fishgpt_watchdog_run")
if marker_p.is_file():
    out["marker"] = marker_p.read_text().strip()

restarts_p = pathlib.Path("/content/.fishgpt_restarts.json")
if restarts_p.is_file():
    try:
        out["restarts"] = json.loads(restarts_p.read_text())
    except Exception:
        pass

launch_p = pathlib.Path("/content/.fishgpt_launch_ts")
if launch_p.is_file():
    try:
        out["launch_age_s"] = max(0.0, now - float(launch_p.read_text().strip()))
    except Exception:
        pass

pid_p = pathlib.Path("/content/.fishgpt_train.pid")
if pid_p.is_file():
    try:
        pid = int(pid_p.read_text().strip())
        out["pid"] = pid
        cmdline_p = pathlib.Path(f"/proc/{pid}/cmdline")
        if cmdline_p.is_file():
            cmd = cmdline_p.read_bytes().decode("utf-8", "ignore")
            out["pid_alive"] = "train.py" in cmd
    except Exception:
        pass

log_p = pathlib.Path("/content/fishgpt_train.log")
if log_p.is_file():
    st = log_p.stat()
    out["log_exists"] = True
    out["log_age_s"] = max(0.0, now - st.st_mtime)
    out["log_size"] = st.st_size
    try:
        with open(log_p, "rb") as f:
            f.seek(max(0, st.st_size - 16384))
            lines = f.read().decode("utf-8", "replace").splitlines()
        out["log_tail"] = "\n".join(lines[-40:])
    except Exception:
        pass

runs_dir = pathlib.Path("/content/runs")
if runs_dir.is_dir():
    mfiles = sorted(runs_dir.glob("*/metrics.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if mfiles:
        try:
            lines = [ln for ln in mfiles[0].read_text().splitlines() if ln.strip()]
            if lines:
                last = json.loads(lines[-1])
                if "step" in last:
                    out["metrics_step"] = int(last["step"])
        except Exception:
            pass

try:
    nv = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    )
    if nv.returncode == 0 and nv.stdout.strip():
        parts = [p.strip() for p in nv.stdout.strip().splitlines()[0].split(",")]
        out["gpu_name"] = parts[0]
        out["gpu_util"] = float(parts[1])
        out["gpu_mem_used_mb"] = float(parts[2])
        out["gpu_mem_total_mb"] = float(parts[3])
        if not out["marker"] and not out["pid_alive"]:
            out["foreign_gpu_busy"] = (out["gpu_util"] >= 10.0 or out["gpu_mem_used_mb"] >= 2048.0)
except Exception:
    pass

print("WATCHDOG_PROBE_JSON:" + json.dumps(out))
"""


def parse_probe_json(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        if line.startswith("WATCHDOG_PROBE_JSON:"):
            return json.loads(line.split("WATCHDOG_PROBE_JSON:", 1)[1])
    raise RuntimeError(f"Missing WATCHDOG_PROBE_JSON in remote output: {stdout[-400:]}")


def _upload_env_file(colab: ColabClient, hf_token: str, hf_repo: str) -> None:
    """Upload HF_TOKEN/FISHGPT_DATA_REPO via Contents API (never lands in argv or Jupyter history)."""
    env_text = f"export HF_TOKEN={shlex.quote(hf_token)}\nexport FISHGPT_DATA_REPO={shlex.quote(hf_repo)}\n"
    fd, tmp_name = tempfile.mkstemp(prefix="fishgpt_env_", suffix=".sh")
    try:
        os.chmod(tmp_name, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(env_text)
        colab.upload(Path(tmp_name), "/content/.fishgpt_env")
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def _bootstrap_vm(colab: ColabClient, run_name: str, hf_token: str, hf_repo: str, repo_root: Path = REPO_ROOT) -> None:
    """Ship repo code, set up env file with 0600 perms, mark run ownership, and install deps."""
    tar_bytes = build_repo_tarball(repo_root)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tmp.write(tar_bytes)
        tar_path = Path(tmp.name)
    try:
        colab.upload(tar_path, "/content/fishgpt_bundle.tar.gz")
    finally:
        tar_path.unlink(missing_ok=True)

    _upload_env_file(colab, hf_token, hf_repo)

    setup_code = f"""
import os, pathlib, subprocess, tarfile

os.chmod("/content/.fishgpt_env", 0o600)
pathlib.Path("/content/.fishgpt_watchdog_run").write_text({run_name!r})
dest = pathlib.Path("/content/fishgpt")
dest.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/fishgpt_bundle.tar.gz", "r:gz") as tar:
    tar.extractall(dest)
pathlib.Path("/content/fishgpt_bundle.tar.gz").unlink(missing_ok=True)

# Install lightweight requirements + fla-core + liger-kernel (Colab already has CUDA PyTorch).
def pip_install(*pkgs):
    cmd = ["pip", "install", "-q", *pkgs]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("pip warning:", (r.stderr or r.stdout)[-500:])
    return r.returncode

rc = pip_install("-r", "/content/fishgpt/requirements.txt")
if rc != 0:
    raise RuntimeError("pip install -r requirements.txt failed")
pip_install("fla-core==0.6.0")
pip_install("liger-kernel")
print("BOOTSTRAP_OK")
"""
    rc, out, err = colab.exec_script(setup_code, timeout=600.0)
    if rc != 0 or "BOOTSTRAP_OK" not in out:
        raise RuntimeError(f"VM bootstrap failed (rc={rc}): {redact((err or out)[-600:], hf_token)}")


def _launch_train(
    colab: ColabClient,
    run_name: str,
    stage: str,
    model: str,
    data_prefix: str,
    train_args: list[str],
    restarts: dict[str, Any],
    kill_pid: int | None = None,
) -> tuple[int, bool]:
    """Launch train.py detached via nohup on the G4 VM and verify PID stays alive for 5s."""
    full_args = [
        "python3", "-u", "/content/fishgpt/train.py",
        stage,
        "--model", model,
        "--run", run_name,
        "--data-prefix", data_prefix,
        "--out", f"/content/runs/{run_name}",
        "--mirror",
        *train_args,
    ]
    cmd_str = " ".join(shlex.quote(a) for a in full_args)
    launch_code = f"""
import json, os, pathlib, signal, subprocess, time

kill_pid = {kill_pid!r}
if kill_pid:
    try:
        os.kill(int(kill_pid), signal.SIGTERM)
        time.sleep(3)
        os.kill(int(kill_pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        pass

pathlib.Path("/content/.fishgpt_restarts.json").write_text(json.dumps({restarts!r}))
pathlib.Path("/content/.fishgpt_launch_ts").write_text(str(time.time()))

wrapper = (
    "set -a; source /content/.fishgpt_env; set +a; "
    "cd /content/fishgpt && "
    f"nohup {cmd_str} >> /content/fishgpt_train.log 2>&1 < /dev/null & echo $!"
)
res = subprocess.run(["bash", "-c", wrapper], capture_output=True, text=True, check=True)
pid = int(res.stdout.strip().splitlines()[-1])
pathlib.Path("/content/.fishgpt_train.pid").write_text(str(pid))
time.sleep(5)
alive = pathlib.Path(f"/proc/{{pid}}/cmdline").is_file()
print(f"LAUNCHED_PID={{pid}} ALIVE={{alive}}")
"""
    rc, out, err = colab.exec_script(launch_code, timeout=90.0)
    if rc != 0:
        raise RuntimeError(f"Launch failed: {(err or out)[-400:]}")
    m = re.search(r"LAUNCHED_PID=(\d+)\s+ALIVE=(True|False)", out)
    if not m:
        raise RuntimeError(f"Unexpected launch output: {out[-400:]}")
    return int(m.group(1)), m.group(2) == "True"


# ---- Watchdog core decision logic (pure, unit-tested) ---------------------------------------


@dataclass
class TickConfig:
    run: str
    stage: str = "pretrain"
    model: str = "fish_l"
    data_prefix: str = "pretrain"
    gpu: str = "G4"
    min_cu: float = 15.0
    stall_minutes: float = 20.0
    compile_grace_minutes: float = 12.0
    max_vm_restarts: int = 2
    max_consecutive_crashes: int = 3
    hf_repo: str = DEFAULT_HF_REPO
    hf_token: str = ""
    train_args: tuple[str, ...] = ()
    repo_root: Path = REPO_ROOT


def _hf_has_final(store, run_name: str) -> bool:
    return store.exists(f"runs/{run_name}/final.pt")


def run_tick(cfg: TickConfig, colab: ColabClient, store, log=print) -> tuple[str, int]:
    """Execute one idempotent watchdog tick. Returns (status_code_name, exit_code)."""
    bal, rate, active = colab.usage()
    cu_str = f"{bal:.2f} CU" if bal is not None else "unknown CU"
    assignments = colab.list_assignments(accelerator=cfg.gpu)

    # 1. Training already finished on HF -> stop any G4 VM belonging to this run and exit DONE.
    if _hf_has_final(store, cfg.run):
        for a in assignments:
            try:
                colab.adopt(a.endpoint)
                rc, out, _ = colab.exec_script(REMOTE_PROBE_SCRIPT, timeout=45.0)
                if rc == 0:
                    probe = parse_probe_json(out)
                    if probe.get("marker") == cfg.run:
                        colab.stop(a.endpoint)
                        log(f"Stopped finished {cfg.gpu} VM {a.endpoint} for run '{cfg.run}'.")
            except Exception as e:
                log(f"Note: could not inspect {a.endpoint} during DONE cleanup: {e}")
        log(f"STATUS: DONE | run={cfg.run} | runs/{cfg.run}/final.pt exists on {cfg.hf_repo} | {cu_str}")
        return "DONE", 0

    # 2. Check if a G4 VM is already active on Colab backend.
    target_vm: G4Assignment | None = None
    probe: dict[str, Any] | None = None

    for a in assignments:
        try:
            colab.adopt(a.endpoint)
            rc, out, err = colab.exec_script(REMOTE_PROBE_SCRIPT, timeout=60.0)
            if rc != 0:
                raise RuntimeError(redact((err or out)[-300:], cfg.hf_token))
            p = parse_probe_json(out)
        except Exception as e:
            # Unresponsive / wedged G4 VM: verify still listed, then stop it so it doesn't leak CU.
            log(f"Warning: {cfg.gpu} VM {a.endpoint} unresponsive ({e}); releasing zombie VM.")
            colab.stop(a.endpoint)
            continue

        marker = p.get("marker")
        if marker and marker != cfg.run:
            log(f"Skipping {cfg.gpu} VM {a.endpoint} (owned by another run: {marker!r}).")
            continue
        if not marker and p.get("foreign_gpu_busy"):
            log(f"Skipping {cfg.gpu} VM {a.endpoint} (unmarked but GPU busy with another workload).")
            continue
        target_vm, probe = a, p
        break

    # 3. Inspect active target G4 VM if found.
    if target_vm is not None and probe is not None:
        tail = redact(probe.get("log_tail", ""), cfg.hf_token)
        step_info = parse_latest_step(tail)
        restarts = dict(probe.get("restarts") or {"consecutive": 0, "last_step": -1, "vm_restarts": 0})
        cur_step = max(step_info.get("step", -1), int(probe.get("metrics_step", -1)))
        if cur_step > restarts.get("last_step", -1):
            restarts["last_step"] = cur_step
            restarts["consecutive"] = 0

        gpu_util = probe.get("gpu_util")
        gpu_mem = probe.get("gpu_mem_used_mb")
        gpu_tot = probe.get("gpu_mem_total_mb")
        log_age = probe.get("log_age_s")
        launch_age = probe.get("launch_age_s")

        if probe.get("pid_alive"):
            in_grace = launch_age is not None and launch_age < cfg.compile_grace_minutes * 60.0
            log_fresh = log_age is not None and log_age <= cfg.stall_minutes * 60.0
            gpu_active = gpu_util is not None and gpu_util >= 5.0
            if in_grace or log_fresh or gpu_active:
                step_desc = (
                    f"step {step_info['step']:,}/{step_info['total_steps']:,} loss {step_info['loss']:.4f} "
                    f"({step_info['tok_s']:,} tok/s)"
                    if step_info else ("warming up / compiling" if in_grace else "running")
                )
                gpu_desc = (
                    f"GPU {gpu_util:.0f}% ({gpu_mem / 1024:.1f}/{gpu_tot / 1024:.0f} GB)"
                    if gpu_util is not None and gpu_mem is not None and gpu_tot else "GPU ok"
                )
                age_desc = f"log_age {int(log_age)}s" if log_age is not None else "no log yet"
                log(f"STATUS: HEALTHY | {cfg.gpu} {target_vm.endpoint} | {step_desc} | {gpu_desc} | {age_desc} | {cu_str}")
                return "HEALTHY", 0

            # Confirmed stall: past compile grace, stale log, AND GPU idle < 5%.
            log(f"STALL DETECTED on {target_vm.endpoint} (log_age={log_age:.0f}s, gpu_util={gpu_util}%). Tail:\n{tail[-800:]}")
            restarts["vm_restarts"] = int(restarts.get("vm_restarts", 0)) + 1
            restarts["consecutive"] = int(restarts.get("consecutive", 0)) + 1
            if restarts["vm_restarts"] > cfg.max_vm_restarts:
                log(f"VM {target_vm.endpoint} stalled {restarts['vm_restarts']} times; stopping and recycling G4.")
                colab.stop(target_vm.endpoint)
                target_vm = None  # fall through to acquire a fresh G4
            else:
                pid, alive = _launch_train(
                    colab, cfg.run, cfg.stage, cfg.model, cfg.data_prefix, list(cfg.train_args),
                    restarts=restarts, kill_pid=probe.get("pid"),
                )
                log(f"STATUS: RESTARTED_STALL | {cfg.gpu} {target_vm.endpoint} | new PID {pid} (alive={alive}) | {cu_str}")
                return "RESTARTED_STALL", 0
        else:
            # Process is not running on target_vm: check if it just finished, fatally crashed, or needs launch.
            if _hf_has_final(store, cfg.run) or "done:" in tail:
                colab.stop(target_vm.endpoint)
                log(f"STATUS: DONE | stopped {cfg.gpu} {target_vm.endpoint} | {cu_str}")
                return "DONE", 0

            fatal = classify_error_tail(tail)
            if fatal:
                colab.stop(target_vm.endpoint)
                log(f"STATUS: FATAL_STOPPED | reason={fatal} | stopped {cfg.gpu} {target_vm.endpoint} | {cu_str}\n"
                    f"--- train.log tail ---\n{tail[-1200:]}")
                return "FATAL_STOPPED", 1

            # Only count as a crash if a previous launch existed (not a brand-new empty VM).
            if probe.get("launch_age_s") is not None:
                restarts["consecutive"] = int(restarts.get("consecutive", 0)) + 1
                if restarts["consecutive"] >= cfg.max_consecutive_crashes:
                    colab.stop(target_vm.endpoint)
                    log(f"STATUS: FATAL_STOPPED | reason={restarts['consecutive']} consecutive crashes without "
                        f"step progress | stopped {cfg.gpu} {target_vm.endpoint} | {cu_str}\n"
                        f"--- train.log tail ---\n{tail[-1200:]}")
                    return "FATAL_STOPPED", 1

            if not probe.get("repo_ready") or not probe.get("marker"):
                _bootstrap_vm(colab, cfg.run, cfg.hf_token, cfg.hf_repo, cfg.repo_root)
            else:
                _upload_env_file(colab, cfg.hf_token, cfg.hf_repo)

            pid, alive = _launch_train(
                colab, cfg.run, cfg.stage, cfg.model, cfg.data_prefix, list(cfg.train_args), restarts=restarts,
            )
            if not alive:
                _, p_out, _ = colab.exec_script(REMOTE_PROBE_SCRIPT, timeout=45.0)
                new_tail = redact(parse_probe_json(p_out).get("log_tail", ""), cfg.hf_token) if "WATCHDOG_PROBE_JSON:" in p_out else ""
                if classify_error_tail(new_tail):
                    colab.stop(target_vm.endpoint)
                    log(f"STATUS: FATAL_STOPPED | exited immediately after launch | stopped {cfg.gpu} {target_vm.endpoint}\n{new_tail[-1000:]}")
                    return "FATAL_STOPPED", 1
            status = "RESTARTED" if probe.get("launch_age_s") is not None else "LAUNCHED"
            log(f"STATUS: {status} | {cfg.gpu} {target_vm.endpoint} | PID {pid} (alive={alive}) | {cu_str}")
            return status, 0

    # 4. No usable G4 VM active -> check CU floor, try to allocate a fresh G4, bootstrap & launch.
    if bal is not None and bal < cfg.min_cu:
        log(f"STATUS: LOW_CU | balance={bal:.2f} CU < min_cu={cfg.min_cu:.2f} | not allocating {cfg.gpu}")
        return "LOW_CU", 0

    ok, msg = colab.new_gpu(cfg.gpu)
    if not ok:
        clean_msg = redact(msg, cfg.hf_token)
        if is_capacity_error(clean_msg):
            log(f"STATUS: G4_UNAVAILABLE | will retry next tick | {cu_str} | detail: {clean_msg[:200]}")
            return "G4_UNAVAILABLE", 0
        log(f"STATUS: ALLOC_ERROR | {cu_str} | {clean_msg[:400]}")
        return "ALLOC_ERROR", 1

    # Bootstrap & launch on the freshly acquired G4.
    try:
        _bootstrap_vm(colab, cfg.run, cfg.hf_token, cfg.hf_repo, cfg.repo_root)
        pid, alive = _launch_train(
            colab, cfg.run, cfg.stage, cfg.model, cfg.data_prefix, list(cfg.train_args),
            restarts={"consecutive": 0, "last_step": -1, "vm_restarts": 0},
        )
        if not alive:
            _, p_out, _ = colab.exec_script(REMOTE_PROBE_SCRIPT, timeout=45.0)
            new_tail = redact(parse_probe_json(p_out).get("log_tail", ""), cfg.hf_token) if "WATCHDOG_PROBE_JSON:" in p_out else ""
            if classify_error_tail(new_tail):
                colab.stop(colab.session_name)
                log(f"STATUS: FATAL_STOPPED | exited immediately on fresh {cfg.gpu} | stopped VM\n{new_tail[-1000:]}")
                return "FATAL_STOPPED", 1
    except Exception as e:
        log(f"Bootstrap/launch failed on newly acquired {cfg.gpu} ({redact(str(e), cfg.hf_token)}); releasing VM.")
        colab.stop(colab.session_name)
        return "BOOTSTRAP_FAILED", 1

    log(f"STATUS: ACQUIRED_AND_LAUNCHED | {cfg.gpu} session={colab.session_name} | PID {pid} (alive={alive}) | {cu_str}")
    return "ACQUIRED_AND_LAUNCHED", 0


def run_probe(cfg: TickConfig, colab: ColabClient, store, log=print) -> tuple[str, int]:
    """One-shot G4 sm_120 kernel check + throughput probe; uploads report to HF and stops VM."""
    report_remote = f"runs/{cfg.run}/g4-probe-report.txt"
    if store.exists(report_remote):
        log(f"STATUS: PROBE_DONE | {report_remote} already exists on {cfg.hf_repo}")
        return "PROBE_DONE", 0

    bal, _, _ = colab.usage()
    cu_str = f"{bal:.2f} CU" if bal is not None else "unknown CU"
    if bal is not None and bal < cfg.min_cu:
        log(f"STATUS: LOW_CU | balance={bal:.2f} CU < min_cu={cfg.min_cu:.2f}")
        return "LOW_CU", 0

    ok, msg = colab.new_gpu(cfg.gpu)
    if not ok:
        clean_msg = redact(msg, cfg.hf_token)
        if is_capacity_error(clean_msg):
            log(f"STATUS: G4_UNAVAILABLE | will retry next tick | {cu_str} | detail: {clean_msg[:200]}")
            return "G4_UNAVAILABLE", 0
        log(f"STATUS: ALLOC_ERROR | {clean_msg[:400]}")
        return "ALLOC_ERROR", 1

    try:
        _bootstrap_vm(colab, cfg.run, cfg.hf_token, cfg.hf_repo, cfg.repo_root)
        probe_code = """
import subprocess, sys
chunks = []
for cmd in [
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
    ["python3", "-u", "/content/fishgpt/gpu_check.py", "7", "8", "9"],
    ["python3", "-u", "/content/fishgpt/gpu_check.py", "g4"],
]:
    chunks.append("\\n=== CMD: " + " ".join(cmd) + " ===\\n")
    r = subprocess.run(cmd, cwd="/content/fishgpt", capture_output=True, text=True)
    chunks.append(r.stdout + r.stderr)
    chunks.append(f"\\n[exit={r.returncode}]\\n")
print("".join(chunks))
"""
        rc, out, err = colab.exec_script(probe_code, timeout=1800.0)
        report = redact(out + ("\nSTDERR:\n" + err if err else ""), cfg.hf_token)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tmp:
            tmp.write(report)
            tmp_path = Path(tmp.name)
        try:
            store.upload(tmp_path, report_remote)
        finally:
            tmp_path.unlink(missing_ok=True)
        log(report[-3000:])
        log(f"STATUS: PROBE_DONE | uploaded {report_remote} | rc={rc} | {cu_str}")
        return "PROBE_DONE", 0 if rc == 0 else 1
    finally:
        colab.stop(colab.session_name)
        log(f"Released {cfg.gpu} probe VM '{colab.session_name}'.")


def cmd_mint_auth() -> int:
    """Run google-colab-cli's official copy-paste OAuth2 flow and output base64 ADC JSON."""
    py = _colab_python()
    code = (
        "import base64, json\n"
        "from importlib import resources\n"
        "from colab_cli.auth import _run_remote_flow\n"
        "cfg = json.loads(resources.files('colab_cli').joinpath('oauth_config.json').read_text())\n"
        "creds = _run_remote_flow(cfg)\n"
        "data = json.loads(creds.to_json())\n"
        "data['type'] = 'authorized_user'\n"
        "b64 = base64.b64encode(json.dumps(data).encode()).decode()\n"
        "print('\\n=== Paste this into Antigravity Remote Project > Environment > COLAB_ADC_JSON_B64 ===')\n"
        "print(b64)\n"
        "print('=== Keep this value private (do not commit to git or paste in chat) ===')\n"
    )
    return subprocess.run([py, "-c", code]).returncode


def cmd_status(cfg: TickConfig, colab: ColabClient, store) -> int:
    bal, rate, active = colab.usage()
    print(f"Colab usage: balance={bal} CU, rate={rate}/hr, active_assignments={active}")
    assignments = colab.list_assignments()
    if not assignments:
        print("Active Colab VMs: none")
    for a in assignments:
        print(f"  VM: {a.endpoint} | {a.accelerator} | {a.machine_shape} | {a.variant}")
    if store is None:
        print(f"HF {cfg.hf_repo}/runs/{cfg.run}: skipped (set HF_TOKEN to inspect HF mirror)")
    else:
        has_final = _hf_has_final(store, cfg.run)
        files = store.list_files(f"runs/{cfg.run}")
        print(f"HF {cfg.hf_repo}/runs/{cfg.run}: final.pt={'YES' if has_final else 'no'} ({len(files)} files)")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab G4 watchdog for fishgpt (Antigravity Remote Agents)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("mint-auth", help="One-time OAuth2 helper to generate COLAB_ADC_JSON_B64 (no gcloud needed)")

    def add_common(sp):
        sp.add_argument("--run", required=True, help="Run name (mirrors to runs/<run>/ on HF)")
        sp.add_argument("--gpu", default="G4", help="Colab GPU accelerator (default: G4)")
        sp.add_argument("--session", default=DEFAULT_SESSION, help="Local Colab session name")
        sp.add_argument("--auth", choices=("adc", "oauth2"), default=None, help="Colab auth strategy (auto-detects ADC)")
        sp.add_argument("--hf-repo", default=(os.environ.get("FISHGPT_DATA_REPO") or DEFAULT_HF_REPO).strip() or DEFAULT_HF_REPO)
        sp.add_argument("--min-cu", type=float, default=15.0, help="Do not allocate new G4 below this CU balance")
        sp.add_argument("--config", default=str(Path(tempfile.gettempdir()) / "fishgpt-watchdog-sessions.json"))

    add_common(sub.add_parser("status", help="Read-only status check"))
    add_common(sub.add_parser("probe", help="Acquire G4, run gpu_check.py 7 8 9 & g4, upload report, stop G4"))

    tick = sub.add_parser("tick", help="One idempotent watchdog tick (acquire/monitor/recover)")
    add_common(tick)
    tick.add_argument("--stage", choices=("pretrain", "chat"), default="pretrain")
    tick.add_argument("--model", default="fish_l")
    tick.add_argument("--data-prefix", default="pretrain")
    tick.add_argument("--stall-minutes", type=float, default=20.0)
    tick.add_argument("--compile-grace-minutes", type=float, default=12.0)
    tick.add_argument("--max-vm-restarts", type=int, default=2)
    tick.add_argument("--max-consecutive-crashes", type=int, default=3)
    tick.add_argument("--loop", action="store_true", help="Loop ticks continuously instead of one-shot")
    tick.add_argument("--interval", type=float, default=900.0, help="Seconds between ticks with --loop (default 900)")
    tick.add_argument("train_args", nargs=argparse.REMAINDER, help="Extra flags after -- passed to train.py")

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.cmd == "mint-auth":
        return cmd_mint_auth()

    auth = resolve_auth_mode(args.auth)
    if auth == "adc" and ensure_adc_from_env() is None:
        print("Error: --auth=adc selected but COLAB_ADC_JSON_B64 / ADC file not found.", file=sys.stderr)
        return 2

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if args.cmd in ("tick", "probe") and not hf_token:
        print("Error: set HF_TOKEN in environment variables before running probe/tick.", file=sys.stderr)
        return 2

    hf_repo = (args.hf_repo or DEFAULT_HF_REPO).strip()
    HubStore = _load_hub_module().HubStore

    store = HubStore(hf_repo) if hf_token else None
    colab = ColabClient(auth=auth, config_path=Path(args.config), session_name=args.session)

    extra = list(getattr(args, "train_args", []))
    if extra and extra[0] == "--":
        extra = extra[1:]

    cfg = TickConfig(
        run=args.run,
        stage=getattr(args, "stage", "pretrain"),
        model=getattr(args, "model", "fish_l"),
        data_prefix=getattr(args, "data_prefix", "pretrain"),
        gpu=args.gpu,
        min_cu=args.min_cu,
        stall_minutes=getattr(args, "stall_minutes", 20.0),
        compile_grace_minutes=getattr(args, "compile_grace_minutes", 12.0),
        max_vm_restarts=getattr(args, "max_vm_restarts", 2),
        max_consecutive_crashes=getattr(args, "max_consecutive_crashes", 3),
        hf_repo=hf_repo,
        hf_token=hf_token,
        train_args=tuple(extra),
    )

    if args.cmd == "status":
        return cmd_status(cfg, colab, store)
    if args.cmd == "probe":
        _, code = run_probe(cfg, colab, store)
        return code

    while True:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"[{ts}] watchdog tick: run={cfg.run} model={cfg.model} gpu={cfg.gpu}")
        status, code = run_tick(cfg, colab, store)
        if not args.loop or status in ("DONE", "FATAL_STOPPED", "LOW_CU"):
            return code
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
