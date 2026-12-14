"""The MoE pilot's report: speeds, run lengths and the verdict. Run after the four speed tests.

    !python -u pilot_report.py speeds --mirror
    !python -u pilot_report.py lengths --rate 12.5 --mirror      # units per hour of this GPU
    !python -u pilot_report.py verdict --rate 12.5               # exit code 0 = pass, 1 = fail

Folders are under the same place train.py writes runs (/content/runs on Colab, runs elsewhere).
speeds.json and lengths.json are also kept on the mirror (runs/pilot/ of FISHGPT_DATA_REPO), so a
Colab disconnect doesn't lose them: a rerun reuses what's saved instead of recomputing it. Both
record the GPU and commit they came from (lengths.json also its rate), and a rerun that reuses them
on another GPU or at another rate says so loudly but carries on: starting over is the owner's call.
The verdict judges only runs that reached the lengths in lengths.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

from fishgpt.data.hub import HubError, HubStore
from fishgpt.train import pilot
from fishgpt.train.loop import _git_commit as git_commit
from fishgpt.train.pilot import PilotError
from prepare_data import PLACEHOLDER
from train import default_out

SPEEDS, LENGTHS = "pilot/speeds.json", "pilot/lengths.json"
SPEEDS_HELP = "run the speed tests and `pilot_report.py speeds` first"
UNKNOWN = "unknown"  # a field a file saved before it existed


class NoMirror(Exception):
    """FISHGPT_DATA_REPO is missing or unfilled."""


def gpu_name() -> str:
    """This runtime's GPU, as speeds.json and lengths.json record it; "cpu" without one."""
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def where_from(saved: dict) -> str:
    """'on <GPU>, commit <commit>', from a saved speeds.json or lengths.json."""
    return f"on {saved.get('gpu') or UNKNOWN}, commit {saved.get('commit') or UNKNOWN}"


def warn_if_other_gpu(saved: dict, what: str) -> None:
    """Reusing numbers from another GPU makes an unfair pilot; say so, and let the owner decide."""
    here = gpu_name()
    if saved.get("gpu") and saved["gpu"] != here:
        print(f"WARNING: the saved {what} come from {saved['gpu']}, but this runtime is {here}. They are reused "
              "as saved. To redo them on this GPU, start the pilot over (see the notebook's pilot section).")


def print_speeds(speeds: dict) -> None:
    for model in pilot.MODELS:
        s = speeds[model]
        memory = f", {s['memory_gb']:.1f} GB" if s.get("memory_gb") is not None else ""
        batch = s.get("micro_batch") or UNKNOWN
        print(f"  {model}: {s['tokens_per_s']:,.0f} tokens/s{memory}, micro-batch {batch}")


def env_store():
    repo = os.environ.get("FISHGPT_DATA_REPO")
    if not repo:
        raise NoMirror("Set FISHGPT_DATA_REPO (the setup cell does this)")
    if PLACEHOLDER in repo:
        raise NoMirror(f"The setup cell still says {PLACEHOLDER}: put your Hugging Face username there and rerun it")
    return HubStore(repo)


def fetch(store, remote: str, local: Path) -> bool:
    """Copy `remote` from the store to `local`; False if the store hasn't got it."""
    if store is None or not store.exists(remote):
        return False
    with tempfile.TemporaryDirectory() as tmp:
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(store.download(remote, Path(tmp)).read_bytes())
    return True


def save(data: dict, local: Path, store, remote: str) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps(data, indent=2) + "\n")
    if store is not None:
        store.upload(local, remote)
        print(f"uploaded {remote} to the mirror")


def saved_json(work: Path, name: str, store) -> tuple[dict, str] | None:
    """A saved speeds.json or lengths.json, and where it came from: this folder, else the store."""
    local = work / name
    source = "the local file"
    if not local.is_file():
        if not fetch(store, f"runs/{name}", local):
            return None
        source = "the mirror"
    return json.loads(local.read_text()), source


def load_speeds(work: Path, store) -> dict:
    found = saved_json(work, SPEEDS, store)
    if found is None:
        raise PilotError(f"{work / SPEEDS} is missing (and not on the mirror): {SPEEDS_HELP}")
    return found[0]


def cmd_speeds(args, work: Path, store) -> int:
    if not any((work / f"speed-{m}").exists() for m in pilot.MODELS):
        found = saved_json(work, SPEEDS, store)
        if found is not None:  # a new machine: the speed runs are gone, their result isn't
            speeds, source = found
            print(f"reusing the saved speeds ({source}), measured {where_from(speeds)}:")
            save(speeds, work / SPEEDS, None, "")
            print_speeds(speeds)
            warn_if_other_gpu(speeds, "speeds")
            return 0
    speeds = {m: {**pilot.read_speed(work / f"speed-{m}"), "micro_batch": pilot.read_micro_batch(work / f"speed-{m}")}
              for m in pilot.MODELS}
    speeds.update(gpu=gpu_name(), commit=git_commit())
    save(speeds, work / SPEEDS, store, f"runs/{SPEEDS}")
    print(f"speeds measured {where_from(speeds)}:")
    print_speeds(speeds)
    return 0


def rate_text(saved: dict) -> str:
    return f"{saved['rate']:g} units/hour" if saved.get("rate") is not None else "an unknown rate"


def cmd_lengths(args, work: Path, store) -> int:
    found = saved_json(work, LENGTHS, store)
    if found is not None:
        lengths, source = found
        (work / LENGTHS).parent.mkdir(parents=True, exist_ok=True)
        (work / LENGTHS).write_text(json.dumps(lengths, indent=2) + "\n")
        print(f"reusing the saved pilot lengths ({source}), not recomputing: chosen for {rate_text(lengths)}, "
              f"{where_from(lengths)}")
    else:
        lengths = {**pilot.pilot_lengths(load_speeds(work, store), args.rate),
                   "rate": args.rate, "gpu": gpu_name(), "commit": git_commit()}
        save(lengths, work / LENGTHS, store, f"runs/{LENGTHS}")
        print(f"pilot lengths for {rate_text(lengths)}, {where_from(lengths)}:")
    print(f"  dense: {lengths['dense_tokens']:,} tokens")
    print(f"  MoE:   {lengths['moe_tokens']:,} tokens")
    print(f"  both runs together: {lengths['hours']:.2f} hours, {lengths['units']:.1f} units")
    if found is not None:
        if lengths.get("rate") is not None and lengths["rate"] != args.rate:
            print(f"WARNING: these lengths were chosen for {lengths['rate']:g} units/hour, but --rate is "
                  f"{args.rate:g}. They are reused as saved, so the pilot keeps its settings. To choose them "
                  "again, start the pilot over (see the notebook's pilot section).")
        warn_if_other_gpu(lengths, "lengths")
    return 0


def cmd_verdict(args, work: Path, store) -> int:
    runs = {}
    for label, name in pilot.RUNS.items():
        local = work / name / "metrics.jsonl"
        if not local.is_file() and not fetch(store, f"runs/{name}/metrics.jsonl", local):
            raise PilotError(f"the {name} run's metrics are not in {local.parent} or on the mirror")
        runs[label] = pilot.read_entries(local)
    speeds = load_speeds(work, store)
    found = saved_json(work, LENGTHS, store)
    if found is None:
        raise PilotError(f"{work / LENGTHS} is missing (and not on the mirror): the verdict checks that each "
                         "pilot run trained its planned length, so run `pilot_report.py lengths` first")
    lengths = found[0]
    result = pilot.verdict(runs["dense"], runs["MoE"], speeds, args.rate, lengths)

    print(f"Speed tests, measured {where_from(speeds)}:")
    print_speeds(speeds)
    print(f"Pilot lengths chosen for {rate_text(lengths)}, {where_from(lengths)}; the runs' final evals:")
    for label, name in pilot.RUNS.items():
        e = result["final"][label]
        print(f"  {name}: final eval loss {e['eval_loss']:.4f} at step {e['step']:,}, {e['tokens']:,} tokens")
    for c in result["criteria"]:  # 4 decimals: a 0.0299 gap mustn't print as 0.030 next to FAIL
        print(f"{c['name']}: {c['value']:.4f}, need at least {c['need']:g}: {'PASS' if c['passed'] else 'FAIL'}")
    print(f"Pilot verdict: {'PASS' if result['passed'] else 'FAIL'}")
    if result["projection"]:
        p = result["projection"]
        print(f"A {pilot.MAIN_RUN_UNITS} units main run would train {p['fish_m_moe_tokens']:,} tokens "
              f"as fish_m_moe, or {p['fish_m_tokens']:,} as fish_m")
    png = work / "pilot" / "pilot.png"
    pilot.draw(runs["dense"], runs["MoE"], png)
    print(f"chart: {png}")
    return 0 if result["passed"] else 1


def main(argv: list[str], store=None, work: Path | None = None) -> int:
    p = argparse.ArgumentParser(prog="pilot_report.py", description="The MoE pilot's report (see the top of pilot_report.py).")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("speeds", help="read the four speed tests and save speeds.json")
    s.add_argument("--mirror", action="store_true", help="also keep speeds.json on the mirror, and reuse it from there")
    n = sub.add_parser("lengths", help="choose the pilot runs' lengths (reusing saved ones)")
    n.add_argument("--rate", type=float, required=True, help="the GPU's compute units per hour")
    n.add_argument("--mirror", action="store_true", help="keep lengths.json on the mirror, and reuse it from there")
    v = sub.add_parser("verdict", help="judge the finished pilot runs")
    v.add_argument("--rate", type=float, help="the GPU's compute units per hour (for the main-run projection)")
    args = p.parse_args(argv)

    work = Path(work) if work is not None else default_out("pilot").parent
    try:
        if args.command == "verdict":  # the mirror is only a fallback for files missing here
            if store is None and os.environ.get("FISHGPT_DATA_REPO") and PLACEHOLDER not in os.environ["FISHGPT_DATA_REPO"]:
                store = env_store()
        elif args.mirror:
            store = store if store is not None else env_store()
        else:
            store = None
        return {"speeds": cmd_speeds, "lengths": cmd_lengths, "verdict": cmd_verdict}[args.command](args, work, store)
    except NoMirror as e:  # "Stopped:" like every other refusal: the notebook points at that line
        print(f"Stopped: {e}")
        return 2
    except (PilotError, HubError) as e:
        print(f"Stopped: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
