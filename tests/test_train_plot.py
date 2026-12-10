"""Checks for the loss chart (fishgpt/train/plot.py)."""

import json

import numpy as np

from fishgpt.train.plot import plot_run, read_metrics, smooth

PNG = b"\x89PNG\r\n\x1a\n"


def write(path, entries):
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))


def a_run(tmp_path, steps=200, every=10, eval_every=50):
    rng = np.random.default_rng(0)
    entries = []
    for step in range(0, steps + 1, every):
        if step:
            entries.append({"step": step, "tokens": step * 1000, "loss": 3 + 8 / (1 + step / 20) + rng.normal(0, 0.1)})
        if step % eval_every == 0:
            entries.append({"step": step, "tokens": step * 1000, "eval_loss": 3.1 + 8 / (1 + step / 20)})
    write(tmp_path / "metrics.jsonl", entries)
    return tmp_path


def test_a_run_folder_becomes_a_png_next_to_its_metrics(tmp_path):
    png = plot_run(a_run(tmp_path))
    assert png == tmp_path / "loss.png" and png.read_bytes().startswith(PNG)


def test_the_chart_can_go_elsewhere_and_needs_only_one_evaluation(tmp_path):
    write(tmp_path / "metrics.jsonl", [{"step": 0, "tokens": 0, "eval_loss": 10.8}])
    png = plot_run(tmp_path / "metrics.jsonl", tmp_path / "charts" / "first.png")
    assert png.read_bytes().startswith(PNG)


def test_an_empty_run_has_no_chart(tmp_path):
    write(tmp_path / "metrics.jsonl", [])
    assert plot_run(tmp_path) is None and not (tmp_path / "loss.png").exists()


def test_steps_logged_twice_after_a_resume_count_once(tmp_path):
    write(tmp_path / "metrics.jsonl", [
        {"step": 10, "loss": 5.0}, {"step": 20, "loss": 4.0}, {"step": 0, "eval_loss": 9.0},
        {"step": 20, "loss": 4.5}, {"step": 30, "loss": 3.0},  # resumed from step 10
    ])
    train, val = read_metrics(tmp_path / "metrics.jsonl")
    assert train == [(10, 5.0), (20, 4.5), (30, 3.0)] and val == [(0, 9.0)]


def test_smoothing_follows_a_trend_without_lagging_even_at_the_ends():
    assert np.allclose(smooth([4.0] * 20), 4.0)
    values = np.linspace(10, 3, 51)
    assert np.allclose(smooth(list(values)), values)  # a moving average would trail behind, most at the end


def test_smoothing_takes_out_most_of_the_noise():
    noise = np.random.default_rng(0).normal(0, 0.1, 800)
    assert smooth(list(3 + noise)).std() < 0.5 * noise.std()


def test_smoothing_keeps_the_steep_start_of_a_run():
    curve = 3 + 8 / (1 + np.arange(300) / 3)  # loss falls fastest at the start
    assert np.abs(smooth(list(curve)) - curve).max() < 0.3  # one fixed window would cut the corner by ~1.7


def test_a_short_run_is_barely_smoothed():
    curve = 11 - 0.035 * np.arange(16) ** 2  # 16 logged steps, the loss falling faster and faster
    assert np.abs(smooth(list(curve)) - curve).max() < 0.05  # 7-point windows would miss by ~0.14
