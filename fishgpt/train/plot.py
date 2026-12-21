"""The loss chart: one run's train and val loss, drawn as a PNG next to its metrics.

    python -m fishgpt.train.plot runs/pretrain-fish_s      # writes runs/pretrain-fish_s/loss.png

The training loop redraws runs/<run>/loss.png each time it logs, and the chart travels to the
mirror with every checkpoint. So during a run it can be opened from Colab's Files panel, or
from the dataset repo's page on Hugging Face.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TRAIN, VAL = "#257de0", "#f47230"  # categorical slots 1 and 2, checked for colour-blind separation
NICE = (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 50)  # tick values for a log axis


def read_metrics(path: Path) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """(step, train loss) and (step, val loss), in step order. A step logged twice (a run that
    resumed from an earlier checkpoint) counts once, with its later value."""
    train, val = {}, {}
    for line in Path(path).read_text().splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:  # a line cut short by a crash
            continue
        if "loss" in entry:
            train[entry["step"]] = entry["loss"]
        if "eval_loss" in entry:
            val[entry["step"]] = entry["eval_loss"]
    return sorted(train.items()), sorted(val.items())


def smooth(values, half_width: int | None = None) -> np.ndarray:
    """Each point replaced by a straight line fitted to its neighbours (half_width either side;
    default about 3% of the points). Unlike a moving average, it doesn't trail behind a falling
    loss, not even at the newest point. Near the start, where the loss falls fastest, the window
    is narrower (a third of the distance from the start), so the steep drop keeps its shape."""
    y = np.asarray(values, dtype=float)
    n = len(y)
    h = half_width or max(1, n // 30)
    index = np.arange(n)
    reach = np.minimum(h, np.maximum(1, index // 3))
    count, su, suu, sy, suy = (np.zeros(n) for _ in range(5))  # sums over each window, with u = offset
    for u in range(-h, h + 1):
        inside = ((index + u >= 0) & (index + u < n) & (abs(u) <= reach)).astype(float)
        neighbour = y[np.clip(index + u, 0, n - 1)] * inside
        count += inside
        su += inside * u
        suu += inside * u * u
        sy += neighbour
        suy += neighbour * u
    spread = count * suu - su * su
    slope = np.divide(count * suy - su * sy, spread, out=np.zeros(n), where=spread > 0)
    return (sy - slope * su) / count  # the fitted line at offset 0


def plot_run(source, png=None, title: str | None = None) -> Path | None:
    """Draw a run's loss chart. `source` is a run folder or its metrics.jsonl; the chart goes to
    `png` (default: loss.png beside the metrics). Returns its path, or None if nothing is logged."""
    source = Path(source)
    metrics = source / "metrics.jsonl" if source.is_dir() else source
    png = Path(png) if png is not None else metrics.parent / "loss.png"
    train, val = read_metrics(metrics)
    if not train and not val:
        return None

    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

    fig = Figure(figsize=(8, 4.5), dpi=150, facecolor=SURFACE)
    ax = fig.add_subplot(facecolor=SURFACE)
    line = dict(solid_capstyle="round", solid_joinstyle="round")
    if train:
        steps, losses = zip(*train)
        ax.plot(steps, losses, color=TRAIN, lw=0.8, alpha=0.3, **line)  # every logged step
        ax.plot(steps, smooth(losses), color=TRAIN, lw=1.6, label="train", **line)
    if val:
        steps, losses = zip(*val)
        ax.plot(steps, losses, color=VAL, lw=1.6, marker="o", ms=5, mec=SURFACE, mew=1.2, label="val", **line)
        ax.annotate(f"{losses[-1]:.3f}", (steps[-1], losses[-1]), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", color=INK, fontsize=9,
                    bbox=dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none"))

    everything = [loss for _, loss in train + val]
    low, high = min(everything), max(everything)
    ticks = [t for t in NICE if low * 0.95 <= t <= high * 1.05]
    if low > 0 and high / low > 1.6 and len(ticks) >= 2:  # a wide range: a log axis keeps the late, slow part readable
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=AXIS, labelcolor=INK_2, labelsize=9, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("step", color=INK_2, fontsize=9)
    ax.set_ylabel("loss", color=INK_2, fontsize=9)
    legend = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for text in legend.get_texts():
        text.set_color(INK_2)

    last = max(step for step, _ in train + val)
    notes = [f"step {last:,}"]
    if val:
        best_step, best = min(val, key=lambda sv: sv[1])
        notes.append(f"best val {best:.3f} at step {best_step:,}")
    if train:
        notes.append("train smoothed; faint line: every logged step")
    ax.set_title(title or f"{metrics.parent.name} loss", loc="left", color=INK, fontsize=12, pad=20)
    ax.text(0, 1.02, "  ·  ".join(notes), transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")

    png.parent.mkdir(parents=True, exist_ok=True)
    tmp = png.with_name(png.name + ".tmp")  # replaced in one go, so a viewer never sees half a file
    fig.savefig(tmp, format="png", facecolor=SURFACE, bbox_inches="tight")
    os.replace(tmp, png)
    return png


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python -m fishgpt.train.plot RUN_FOLDER [RUN_FOLDER ...]   (or paths to metrics.jsonl)")
        return 2
    for source in argv:
        png = plot_run(source)
        print(png if png is not None else f"{source}: nothing logged yet")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
