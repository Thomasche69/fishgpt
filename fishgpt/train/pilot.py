"""The MoE pilot's numbers: speeds, run lengths, the verdict and its chart. pilot_report.py is the command.

The pilot trains a dense and an MoE model for equal GPU time, then asks three questions before
a big MoE run is paid for: does the MoE reach a lower loss, is the bigger MoE fast enough, and
do all its experts get used. Every number comes from the runs' metrics.jsonl files (and a speed
test's micro-batch from its train.log).
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
from pathlib import Path

from fishgpt.train.plot import AXIS, GRID, INK, INK_2, SURFACE, TRAIN, VAL

LOSS_MARGIN = 0.03  # the MoE's final eval loss must beat the dense one by this much
SPEED_RATIO = 0.70  # fish_m_moe tokens/s as a share of fish_m's
MIN_SHARE = 0.25  # the quietest expert's share of tokens, averaged over the end of the run
LAST_FRACTION = 0.10  # "the end of the run": this share of the MoE's train log lines
BUDGET_UNITS = 25.0  # compute units both pilot runs together may cost
TARGET_TOKENS = 500_000_000  # the dense pilot's length when the budget allows
FLOOR_TOKENS = 300_000_000  # a shorter pilot says too little: stop instead
MAIN_RUN_UNITS = 550  # what the big MoE run would spend
MODELS = ("fish_s", "fish_s_moe", "fish_m", "fish_m_moe")
RUNS = {"dense": "pilot-dense", "MoE": "pilot-moe"}  # each pilot run's folder, here and on the mirror
WARMUP_ENTRIES = 3  # the first speed readings include startup and compilation
MIN_ENTRIES = 3

# One definition, used by the verdict and by the printed report.
LOSS_NAME = f"MoE eval loss beats dense by {LOSS_MARGIN:g}"
SPEED_NAME = "fish_m_moe speed vs fish_m"
SHARE_NAME = f"quietest expert's share (last {LAST_FRACTION:.0%})"
CRITERIA = (LOSS_NAME, SPEED_NAME, SHARE_NAME)


class PilotError(Exception):
    pass


# ---- reading metrics -------------------------------------------------------------------------


def _parse(path: Path) -> list[dict]:
    entries = []
    for line in Path(path).read_text().splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:  # a line cut short by a crash
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


def dedupe(entries: list[dict]) -> list[dict]:
    """The entries in step order, train lines then eval lines. A step logged twice (a run that
    resumed from an earlier checkpoint) counts once, with its later entry, as plot.py does."""
    train = {e["step"]: e for e in entries if "loss" in e and "step" in e}
    evals = {e["step"]: e for e in entries if "eval_loss" in e and "step" in e}
    return [train[s] for s in sorted(train)] + [evals[s] for s in sorted(evals)]


def read_entries(path: Path) -> list[dict]:
    """A run's metrics.jsonl as deduplicated entries (see dedupe)."""
    return dedupe(_parse(path))


def read_speed(run_dir: Path) -> dict:
    """A speed test's steady tokens per second (median) and its peak memory."""
    path = Path(run_dir) / "metrics.jsonl"
    if not path.is_file():
        raise PilotError(f"{run_dir}: no metrics.jsonl (is the speed test run?)")
    steady = [e for e in _parse(path) if "loss" in e][WARMUP_ENTRIES:]
    if len(steady) < MIN_ENTRIES:
        # Running out of memory or crashing also leaves too few lines, so don't guess the cause.
        raise PilotError(f"{run_dir}: the run logged too few steady lines ({len(steady)} after the first "
                         f"{WARMUP_ENTRIES}; need {MIN_ENTRIES}). Look at the end of its train.log for why it stopped")
    memory = [e["memory_gb"] for e in steady if e.get("memory_gb") is not None]
    return {"tokens_per_s": statistics.median(e["tokens_per_s"] for e in steady),
            "memory_gb": max(memory) if memory else None}


# The loop's first log line: "starting: N steps of T tokens (accumulation x micro-batch x seq_len), ..."
_STARTING = re.compile(r"^starting: .*?\((\d+) x (\d+) x (\d+)\)", re.MULTILINE)


def read_micro_batch(run_dir: Path) -> int | None:
    """The micro-batch a run trained with, from the newest "starting:" line of its train.log;
    None if there is no log or it doesn't say."""
    log = Path(run_dir) / "train.log"
    starts = _STARTING.findall(log.read_text()) if log.is_file() else []
    return int(starts[-1][1]) if starts else None


# ---- lengths ---------------------------------------------------------------------------------


def pilot_lengths(speeds: dict, units_per_hour: float, batch_tokens: int = 2**19) -> dict:
    """How long each pilot run trains. Both take the same GPU time, so the MoE (slower per token)
    sees fewer tokens. 'hours' and 'units' are the totals for both runs."""
    if not units_per_hour > 0:
        raise PilotError(f"the GPU's rate must be above 0 units per hour (got {units_per_hour})")
    dense_speed, moe_speed = speeds["fish_s"]["tokens_per_s"], speeds["fish_s_moe"]["tokens_per_s"]
    affordable = dense_speed * 3600 * (BUDGET_UNITS / units_per_hour) / 2
    dense = int(min(TARGET_TOKENS, affordable)) // batch_tokens * batch_tokens
    if dense < FLOOR_TOKENS:
        raise PilotError(f"{BUDGET_UNITS:g} units buy only {dense:,} dense tokens at {units_per_hour:g} units/hour "
                         f"and {dense_speed:,.0f} tokens/s (need at least {FLOOR_TOKENS:,}); the pilot is too short to judge")
    moe = int(dense * moe_speed / dense_speed) // batch_tokens * batch_tokens
    hours = 2 * dense / dense_speed / 3600
    return {"dense_tokens": dense, "moe_tokens": moe, "hours": hours, "units": hours * units_per_hour}


# ---- the verdict -----------------------------------------------------------------------------


def final_eval(entries: list[dict], name: str, planned_tokens: int | None = None) -> dict:
    """A pilot run's last eval entry. Given its planned length, the run must have reached it:
    a training cell that stops early (out of memory, a loss spike, the mirror) doesn't stop the
    notebook, and a half-finished run, here or fetched from the mirror, would decide the verdict."""
    evals = [e for e in entries if "eval_loss" in e]
    if not evals:
        raise PilotError(f"the {name} pilot run ({RUNS[name]}) has no eval entries yet")
    last = max(evals, key=lambda e: e["step"])
    tokens = last.get("tokens")
    if planned_tokens is not None and tokens != planned_tokens:
        where = (f"the {name} pilot run ({RUNS[name]}) ends with an eval at step {last['step']:,}, "
                 + (f"{tokens:,} tokens" if tokens is not None else "unknown tokens")
                 + f", but lengths.json plans {planned_tokens:,} tokens")
        if tokens is not None and tokens > planned_tokens:
            raise PilotError(f"{where}: the run and lengths.json come from different attempts")
        raise PilotError(f"{where}: it hasn't finished. Run its training cell again (it carries on from its "
                         "checkpoint), then the verdict")
    return last


def verdict(dense: list[dict], moe: list[dict], speeds: dict, units_per_hour: float | None,
            lengths: dict | None = None) -> dict:
    """The three pass criteria on the pilot's metrics, and what the main run would get. Given
    lengths.json's contents, each run must have finished its planned length first (see final_eval).
    "final" holds each run's last eval entry."""
    dense, moe = dedupe(dense), dedupe(moe)
    final = {"dense": final_eval(dense, "dense", lengths["dense_tokens"] if lengths else None),
             "MoE": final_eval(moe, "MoE", lengths["moe_tokens"] if lengths else None)}
    gap = final["dense"]["eval_loss"] - final["MoE"]["eval_loss"]
    ratio = speeds["fish_m_moe"]["tokens_per_s"] / speeds["fish_m"]["tokens_per_s"]
    shares = [e["expert_min_share"] for e in moe if "loss" in e and "expert_min_share" in e]
    if not shares:
        raise PilotError("the MoE pilot run has no train entries with expert_min_share")
    last = shares[-max(1, math.ceil(LAST_FRACTION * len(shares))):]
    share = sum(last) / len(last)

    criteria = [
        {"name": LOSS_NAME, "value": gap, "need": LOSS_MARGIN, "passed": round(gap, 9) >= LOSS_MARGIN},
        {"name": SPEED_NAME, "value": ratio, "need": SPEED_RATIO, "passed": ratio >= SPEED_RATIO},
        {"name": SHARE_NAME, "value": share, "need": MIN_SHARE, "passed": share >= MIN_SHARE},
    ]
    projection = None
    if units_per_hour and units_per_hour > 0:
        seconds = MAIN_RUN_UNITS / units_per_hour * 3600
        projection = {"fish_m_moe_tokens": int(seconds * speeds["fish_m_moe"]["tokens_per_s"]),
                      "fish_m_tokens": int(seconds * speeds["fish_m"]["tokens_per_s"])}
    return {"criteria": criteria, "passed": all(c["passed"] for c in criteria), "projection": projection,
            "final": final}


# ---- the chart -------------------------------------------------------------------------------


def draw(dense: list[dict], moe: list[dict], path: Path) -> None:
    """Validation loss against training minutes, dense and MoE on one chart."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(8, 4.5), dpi=150, facecolor=SURFACE)
    ax = fig.add_subplot(facecolor=SURFACE)
    series = []
    for label, entries, colour in (("dense", dense, TRAIN), ("MoE", moe, VAL)):
        points = [(e["minutes"], e["eval_loss"]) for e in dedupe(entries) if "eval_loss" in e and "minutes" in e]
        if not points:
            continue
        x, y = zip(*points)
        ax.plot(x, y, color=colour, lw=2, marker="o", ms=4, mec=SURFACE, mew=1, label=label,
                solid_capstyle="round", solid_joinstyle="round")
        series.append((label, x[-1], y[-1]))
    # Direct end labels, the lower line's below its point so two close lines don't overprint.
    lowest = min((s[2] for s in series), default=None)
    for label, x, y in series:
        below = len(series) > 1 and y == lowest
        ax.annotate(f"{label} {y:.3f}", (x, y), xytext=(8, -4 if below else 4), textcoords="offset points",
                    ha="left", va="top" if below else "bottom", color=INK, fontsize=9)
    if series:
        low, high = ax.get_xlim()
        ax.set_xlim(low, high + (high - low) * 0.18)  # room for the end labels
        ax.margins(y=0.1)  # and for the lower label below its point

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=AXIS, labelcolor=INK_2, labelsize=9, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("training minutes", color=INK_2, fontsize=9)
    ax.set_ylabel("validation loss", color=INK_2, fontsize=9)
    if series:
        legend = ax.legend(frameon=False, fontsize=9, loc="upper right")
        for text in legend.get_texts():
            text.set_color(INK_2)
    ax.set_title("Validation loss against training minutes: dense vs MoE pilot", loc="left", color=INK,
                 fontsize=12, pad=12)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fig.savefig(tmp, format="png", facecolor=SURFACE, bbox_inches="tight")
    os.replace(tmp, path)
