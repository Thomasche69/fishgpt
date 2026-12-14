"""The pilot report: speeds, run lengths and the verdict, on synthetic metrics (no GPU, no Hub)."""

import json

import pytest

import pilot_report
from fishgpt.data.hub import LocalStore
from fishgpt.train import pilot
from fishgpt.train.pilot import PilotError
from pilot_report import main

BATCH = 2**19
H100, A100 = "NVIDIA H100 80GB HBM3", "NVIDIA A100-SXM4-80GB"


def write_metrics(folder, lines):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def speed_run(work, model, rates, memory=20.0, micro_batch=16):
    """A speed test's metrics, and its train.log's "starting:" line, which names the micro-batch."""
    write_metrics(work / f"speed-{model}", [{"step": i + 1, "loss": 5.0, "tokens_per_s": r, "memory_gb": memory}
                                            for i, r in enumerate(rates)])
    (work / f"speed-{model}" / "train.log").write_text(
        f"\n=== 2026-12-13T10:00:00+00:00: train.py pretrain --model {model} --run speed-{model}\n"
        f"starting: 953 steps of 524,288 tokens ({256 // micro_batch} x {micro_batch} x 2048), warmup 200, "
        "decay over the last 191; Muon 40.0M parameters, AdamW 25.6M\n")


def speeds(small=300_000, small_moe=240_000, medium=100_000, medium_moe=80_000, **saved):
    """speeds.json's contents; `saved` adds its other fields (gpu, commit)."""
    def one(rate):
        return {"tokens_per_s": rate, "memory_gb": 30.0}
    return {"fish_s": one(small), "fish_s_moe": one(small_moe), "fish_m": one(medium), "fish_m_moe": one(medium_moe),
            **saved}


def run_lines(final_eval, min_share=0.4, steps=20):
    """Train lines for `steps` steps (MoE fields when min_share is given) and two eval lines."""
    lines = []
    for step in range(1, steps + 1):
        line = {"step": step, "tokens": step * BATCH, "loss": 4.0, "tokens_per_s": 1000.0}
        if min_share is not None:
            line.update(balance_loss=1.0, expert_min_share=min_share, expert_max_share=0.9)
        lines.append(line)
    lines.append({"step": steps // 2, "tokens": steps // 2 * BATCH, "eval_loss": final_eval + 0.5, "minutes": 5.0})
    lines.append({"step": steps, "tokens": steps * BATCH, "eval_loss": final_eval, "minutes": 10.0})
    return lines


def planned(dense_steps=20, moe_steps=20, **saved):
    """lengths.json's contents for runs of these many steps; `saved` adds its other fields."""
    return {"dense_tokens": dense_steps * BATCH, "moe_tokens": moe_steps * BATCH, "hours": 0.5, "units": 5.0, **saved}


def pilot_runs(work, dense_eval=3.0, moe_eval=2.9, min_share=0.4, fast=True, dense_steps=20, moe_steps=20):
    """Both pilot runs' metrics, with speeds.json and lengths.json planning 20 steps each."""
    write_metrics(work / "pilot-dense", run_lines(dense_eval, None, steps=dense_steps))
    write_metrics(work / "pilot-moe", run_lines(moe_eval, min_share, steps=moe_steps))
    (work / "pilot").mkdir(parents=True, exist_ok=True)
    (work / "pilot" / "speeds.json").write_text(json.dumps(speeds(medium_moe=80_000 if fast else 69_000,
                                                                  gpu=H100, commit="abc123")))
    (work / "pilot" / "lengths.json").write_text(json.dumps(planned(rate=10.0, gpu=H100, commit="abc123")))


@pytest.fixture
def on_gpu(monkeypatch):
    """Pretend to run on a GPU at a commit: call it with the GPU's name (and a commit)."""
    def set_to(name, commit="abc123"):
        monkeypatch.setattr(pilot_report, "gpu_name", lambda: name)
        monkeypatch.setattr(pilot_report, "git_commit", lambda: commit)
    return set_to


# ---- read_speed ----------------------------------------------------------------------------


def test_speed_uses_steady_state_windows(tmp_path):
    speed_run(tmp_path, "fish_s", [100, 100, 100, 1000, 1010, 990])
    got = pilot.read_speed(tmp_path / "speed-fish_s")
    assert got == {"tokens_per_s": 1000, "memory_gb": 20.0}


def test_a_missing_or_short_speed_run_is_named(tmp_path):
    with pytest.raises(PilotError, match="speed-nothing"):
        pilot.read_speed(tmp_path / "speed-nothing")
    speed_run(tmp_path, "fish_s", [100, 100, 100, 1000])
    with pytest.raises(PilotError, match="speed-fish_s"):
        pilot.read_speed(tmp_path / "speed-fish_s")


def test_a_short_speed_run_points_at_its_train_log(tmp_path):
    """Too few lines can mean an out-of-memory crash, not too short a test: say where to look."""
    speed_run(tmp_path, "fish_m_moe", [100, 100, 100, 1000])
    with pytest.raises(PilotError) as e:
        pilot.read_speed(tmp_path / "speed-fish_m_moe")
    assert "train.log" in str(e.value) and "longer" not in str(e.value)


def test_the_micro_batch_comes_from_the_train_log(tmp_path):
    speed_run(tmp_path, "fish_s", [1000] * 6, micro_batch=16)
    assert pilot.read_micro_batch(tmp_path / "speed-fish_s") == 16
    log = tmp_path / "speed-fish_s" / "train.log"
    log.write_text(log.read_text() + "resumed at step 40 of 953 (0.02B tokens so far)\n"
                   "starting: 953 steps of 524,288 tokens (32 x 8 x 2048), warmup 200\n")
    assert pilot.read_micro_batch(tmp_path / "speed-fish_s") == 8  # the newest start
    log.unlink()
    assert pilot.read_micro_batch(tmp_path / "speed-fish_s") is None
    log.write_text("=== 2026-12-13: train.py pretrain\nStopped: the GPU ran out of memory\n")
    assert pilot.read_micro_batch(tmp_path / "speed-fish_s") is None


def test_a_cpu_speed_run_has_no_memory(tmp_path):
    write_metrics(tmp_path / "r", [{"step": i, "loss": 1.0, "tokens_per_s": 5.0} for i in range(6)])
    assert pilot.read_speed(tmp_path / "r")["memory_gb"] is None


# ---- pilot_lengths -------------------------------------------------------------------------


def test_full_length_when_affordable():
    got = pilot.pilot_lengths(speeds(), units_per_hour=10)
    assert got["dense_tokens"] == 500_000_000 // BATCH * BATCH
    assert got["moe_tokens"] == int(got["dense_tokens"] * 0.8) // BATCH * BATCH
    assert got["units"] < 25


def test_lengths_shrink_to_the_budget():
    got = pilot.pilot_lengths(speeds(), units_per_hour=36)
    assert 300_000_000 < got["dense_tokens"] < 500_000_000
    assert got["dense_tokens"] == pytest.approx(375_000_000, rel=0.01)
    assert got["units"] == pytest.approx(25, rel=0.01)
    assert got["hours"] * 36 == pytest.approx(got["units"])


def test_lengths_below_the_floor_stop_with_numbers():
    with pytest.raises(PilotError) as e:
        pilot.pilot_lengths(speeds(), units_per_hour=60)
    assert f"{225_000_000 // BATCH * BATCH:,}" in str(e.value)  # the dense tokens 25 units buy
    assert "60" in str(e.value)  # the rate


def test_a_zero_rate_is_refused():
    with pytest.raises(PilotError, match="rate"):
        pilot.pilot_lengths(speeds(), units_per_hour=0)


def test_lengths_are_reused_after_a_restart(tmp_path, capsys):
    work, store = tmp_path / "work", LocalStore(tmp_path / "mirror")
    (work / "pilot").mkdir(parents=True)
    (work / "pilot" / "speeds.json").write_text(json.dumps(speeds()))
    assert main(["lengths", "--rate", "10", "--mirror"], store=store, work=work) == 0
    first = json.loads((work / "pilot" / "lengths.json").read_text())
    assert store.exists("runs/pilot/lengths.json")

    (work / "pilot" / "lengths.json").unlink()  # a new Colab machine: nothing local
    (work / "pilot" / "speeds.json").write_text(json.dumps(speeds(small=150_000, small_moe=100_000)))
    capsys.readouterr()
    assert main(["lengths", "--rate", "10", "--mirror"], store=store, work=work) == 0
    out = capsys.readouterr().out
    assert "reus" in out and "mirror" in out
    assert f"{first['dense_tokens']:,}" in out
    assert json.loads((work / "pilot" / "lengths.json").read_text()) == first


def test_lengths_without_the_mirror_variable_say_so(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("FISHGPT_DATA_REPO", raising=False)
    assert main(["lengths", "--rate", "10", "--mirror"], work=tmp_path) == 2
    assert "FISHGPT_DATA_REPO" in capsys.readouterr().out


def test_speeds_are_written_and_uploaded(tmp_path, capsys):
    store = LocalStore(tmp_path / "mirror")
    for name, rate in zip(pilot.MODELS, (300_000, 240_000, 100_000, 80_000)):
        speed_run(tmp_path, name, [10, 10, 10, rate, rate, rate])
    assert main(["speeds", "--mirror"], store=store, work=tmp_path) == 0
    saved = json.loads((tmp_path / "pilot" / "speeds.json").read_text())
    assert saved["fish_m_moe"]["tokens_per_s"] == 80_000
    assert store.exists("runs/pilot/speeds.json")
    assert "runs/pilot/speeds.json" in capsys.readouterr().out


def test_a_missing_speed_run_stops_with_its_name(tmp_path, capsys):
    assert main(["speeds"], work=tmp_path) == 2
    assert "Stopped:" in capsys.readouterr().out


def four_speed_runs(work):
    for name, rate in zip(pilot.MODELS, (300_000, 240_000, 100_000, 80_000)):
        speed_run(work, name, [10, 10, 10, rate, rate, rate])


def test_speeds_record_the_gpu_commit_and_micro_batch(tmp_path, capsys, on_gpu):
    on_gpu(H100, "abc123")
    four_speed_runs(tmp_path)
    assert main(["speeds"], work=tmp_path) == 0
    saved = json.loads((tmp_path / "pilot" / "speeds.json").read_text())
    assert saved["gpu"] == H100 and saved["commit"] == "abc123"
    assert all(saved[m]["micro_batch"] == 16 for m in pilot.MODELS)
    out = capsys.readouterr().out
    assert H100 in out and "abc123" in out and "micro-batch 16" in out


def test_lengths_record_the_rate_gpu_and_commit(tmp_path, on_gpu):
    on_gpu(H100, "abc123")
    (tmp_path / "pilot").mkdir(parents=True)
    (tmp_path / "pilot" / "speeds.json").write_text(json.dumps(speeds()))
    assert main(["lengths", "--rate", "12.5"], work=tmp_path) == 0
    saved = json.loads((tmp_path / "pilot" / "lengths.json").read_text())
    assert (saved["rate"], saved["gpu"], saved["commit"]) == (12.5, H100, "abc123")


def test_reused_speeds_show_where_they_were_measured_and_warn_on_another_gpu(tmp_path, capsys, on_gpu):
    store, work = LocalStore(tmp_path / "mirror"), tmp_path / "first"
    on_gpu(A100, "old456")
    four_speed_runs(work)
    assert main(["speeds", "--mirror"], store=store, work=work) == 0

    on_gpu(H100, "new789")  # a second attempt, on another GPU: the old speeds are on the mirror
    capsys.readouterr()
    assert main(["speeds", "--mirror"], store=store, work=tmp_path / "second") == 0  # a warning, not a refusal
    out = capsys.readouterr().out
    assert "reusing" in out and A100 in out and "old456" in out and "micro-batch 16" in out
    assert "WARNING" in out and H100 in out

    capsys.readouterr()
    on_gpu(A100, "new789")
    assert main(["speeds", "--mirror"], store=store, work=tmp_path / "third") == 0
    assert "WARNING" not in capsys.readouterr().out


def test_reused_lengths_warn_on_another_rate_or_gpu(tmp_path, capsys, on_gpu):
    store, work = LocalStore(tmp_path / "mirror"), tmp_path / "work"
    (work / "pilot").mkdir(parents=True)
    (work / "pilot" / "speeds.json").write_text(json.dumps(speeds()))
    on_gpu(H100)
    assert main(["lengths", "--rate", "10", "--mirror"], store=store, work=work) == 0
    first = json.loads((work / "pilot" / "lengths.json").read_text())

    capsys.readouterr()
    assert main(["lengths", "--rate", "10", "--mirror"], store=store, work=work) == 0  # the same: no warning
    out = capsys.readouterr().out
    assert "reusing" in out and "10 units/hour" in out and H100 in out and "WARNING" not in out

    assert main(["lengths", "--rate", "14", "--mirror"], store=store, work=work) == 0
    out = capsys.readouterr().out
    assert "WARNING" in out and "14" in out and "10" in out
    assert json.loads((work / "pilot" / "lengths.json").read_text()) == first  # reused, not recomputed

    on_gpu(A100)
    assert main(["lengths", "--rate", "10", "--mirror"], store=store, work=work) == 0
    out = capsys.readouterr().out
    assert "WARNING" in out and A100 in out and H100 in out


def test_files_saved_before_these_fields_still_work(tmp_path, capsys, on_gpu):
    """speeds.json and lengths.json from before the gpu, commit, rate and micro-batch fields:
    each missing field reads as unknown, and nothing is compared with it."""
    on_gpu(H100)
    store = LocalStore(tmp_path / "mirror")
    pilot_runs(tmp_path / "old")
    (tmp_path / "old" / "pilot" / "speeds.json").write_text(json.dumps(speeds()))
    (tmp_path / "old" / "pilot" / "lengths.json").write_text(json.dumps(planned()))
    for name in ("pilot/speeds.json", "pilot/lengths.json"):
        store.upload(tmp_path / "old" / name, f"runs/{name}")
    work = tmp_path / "new"
    assert main(["speeds", "--mirror"], store=store, work=work) == 0
    assert main(["lengths", "--rate", "10", "--mirror"], store=store, work=work) == 0
    for name in ("pilot-dense", "pilot-moe"):
        write_metrics(work / name, pilot.read_entries(tmp_path / "old" / name / "metrics.jsonl"))
    assert main(["verdict", "--rate", "10"], store=store, work=work) == 0
    out = capsys.readouterr().out
    assert "unknown" in out and "WARNING" not in out


def test_every_way_lengths_can_stop_says_stopped(tmp_path, capsys, monkeypatch):
    """The notebook's lengths cell points at the "Stopped:" line above it, whatever the reason."""
    monkeypatch.delenv("FISHGPT_DATA_REPO", raising=False)
    assert main(["lengths", "--rate", "10", "--mirror"], work=tmp_path) == 2  # no mirror set up
    assert main(["lengths", "--rate", "10"], work=tmp_path) == 2  # no speeds
    (tmp_path / "pilot").mkdir(parents=True)
    (tmp_path / "pilot" / "speeds.json").write_text(json.dumps(speeds()))
    assert main(["lengths", "--rate", "60"], work=tmp_path) == 2  # under 0.3B tokens
    lines = capsys.readouterr().out.splitlines()
    assert len([line for line in lines if line.startswith("Stopped:")]) == 3, lines


# ---- verdict -------------------------------------------------------------------------------


def verdict(dense_eval=3.0, moe_eval=2.9, min_share=0.4, moe_speed=80_000, rate=10):
    dense = run_lines(dense_eval, None)
    moe = run_lines(moe_eval, min_share)
    return pilot.verdict(dense, moe, speeds(medium_moe=moe_speed), rate)


def passed(result):
    return [c["passed"] for c in result["criteria"]]


def test_verdict_passes_when_all_three_hold():
    result = verdict()
    assert result["passed"] is True
    assert passed(result) == [True, True, True]
    assert len(result["criteria"]) == 3


def test_verdict_fails_on_a_small_loss_gain():
    result = verdict(dense_eval=3.0, moe_eval=3.0 - 0.029)
    assert passed(result) == [False, True, True] and result["passed"] is False
    assert result["criteria"][0]["value"] == pytest.approx(0.029)
    assert result["criteria"][0]["need"] == pilot.LOSS_MARGIN


def test_verdict_fails_on_a_slow_moe():
    result = verdict(moe_speed=69_000)
    assert passed(result) == [True, False, True]
    assert result["criteria"][1]["value"] == pytest.approx(0.69)


def test_verdict_fails_on_a_starved_expert():
    result = verdict(min_share=0.24)
    assert passed(result) == [True, True, False]
    assert result["criteria"][2]["value"] == pytest.approx(0.24)


def test_the_last_tenth_of_the_log_is_what_counts():
    dense, moe = run_lines(3.0, None), run_lines(2.9, 0.4, steps=20)
    for line in moe:
        if "expert_min_share" in line and line["step"] > 18:  # the last 10% of 20 lines is 2 lines
            line["expert_min_share"] = 0.1
    result = pilot.verdict(dense, moe, speeds(), 10)
    assert result["criteria"][2]["value"] == pytest.approx(0.1)


def test_a_resumed_step_counts_once_with_its_later_value():
    dense, moe = run_lines(3.0, None), run_lines(2.9, 0.4)
    moe.append({"step": 20, "loss": 4.0, "tokens_per_s": 1.0, "expert_min_share": 0.1})  # logged again
    result = pilot.verdict(dense, moe, speeds(), 10)
    assert result["criteria"][2]["value"] == pytest.approx((0.4 + 0.1) / 2)  # steps 19, 20


def test_the_final_eval_is_the_highest_step():
    dense = run_lines(3.0, None) + [{"step": 5, "eval_loss": 9.0, "minutes": 1.0}]  # logged late, but early
    result = pilot.verdict(dense, run_lines(2.9, 0.4), speeds(), 10)
    assert result["criteria"][0]["value"] == pytest.approx(0.1)


def test_a_run_without_evals_is_named():
    with pytest.raises(PilotError, match="dense"):
        pilot.verdict([{"step": 1, "loss": 1.0}], run_lines(2.9, 0.4), speeds(), 10)
    with pytest.raises(PilotError, match="MoE"):
        pilot.verdict(run_lines(3.0, None), [{"step": 1, "loss": 1.0}], speeds(), 10)


def test_a_run_short_of_its_planned_length_is_refused():
    with pytest.raises(PilotError) as e:
        pilot.verdict(run_lines(3.0, None, steps=10), run_lines(2.9, 0.4), speeds(), 10, lengths=planned())
    assert "dense" in str(e.value) and f"{10 * BATCH:,}" in str(e.value) and f"{20 * BATCH:,}" in str(e.value)
    with pytest.raises(PilotError, match="MoE"):
        pilot.verdict(run_lines(3.0, None), run_lines(2.9, 0.4, steps=12), speeds(), 10, lengths=planned())
    with pytest.raises(PilotError, match="dense"):  # past its length: lengths.json is from another attempt
        pilot.verdict(run_lines(3.0, None, steps=30), run_lines(2.9, 0.4), speeds(), 10, lengths=planned())


def test_two_finished_runs_are_judged_with_their_final_evals():
    result = pilot.verdict(run_lines(3.0, None), run_lines(2.9, 0.4), speeds(), 10, lengths=planned())
    assert result["passed"] is True
    assert result["final"]["dense"] == {"step": 20, "tokens": 20 * BATCH, "eval_loss": 3.0, "minutes": 10.0}
    assert result["final"]["MoE"]["eval_loss"] == 2.9


def test_a_moe_run_without_shares_is_refused():
    with pytest.raises(PilotError, match="expert_min_share"):
        pilot.verdict(run_lines(3.0, None), run_lines(2.9, None), speeds(), 10)


def test_projection_for_the_main_run():
    result = pilot.verdict(run_lines(3.0, None), run_lines(2.9, 0.4), speeds(medium=100_000), 10)
    assert result["projection"]["fish_m_tokens"] == int(550 / 10 * 3600 * 100_000)
    assert result["projection"]["fish_m_moe_tokens"] == int(550 / 10 * 3600 * 80_000)
    assert pilot.verdict(run_lines(3.0, None), run_lines(2.9, 0.4), speeds(), None)["projection"] is None


# ---- the command ---------------------------------------------------------------------------


def test_the_report_prints_every_criterion_and_its_verdict(tmp_path, capsys):
    pilot_runs(tmp_path)
    assert main(["verdict", "--rate", "10"], work=tmp_path) == 0
    out = capsys.readouterr().out
    for name in pilot.CRITERIA:
        assert name in out
    assert out.count("PASS") >= 4  # three criteria and the overall line
    assert "FAIL" not in out
    assert "550 units" in out
    assert (tmp_path / "pilot" / "pilot.png").stat().st_size > 0


def test_the_report_prints_the_numbers_behind_the_verdict(tmp_path, capsys):
    """Each run's final eval loss, step and tokens; the four speeds; where they were measured."""
    pilot_runs(tmp_path)
    assert main(["verdict", "--rate", "10"], work=tmp_path) == 0
    out = capsys.readouterr().out
    for run, loss in (("pilot-dense", "3.0000"), ("pilot-moe", "2.9000")):
        line = next(line for line in out.splitlines() if line.lstrip().startswith(run))
        assert loss in line and "step 20" in line and f"{20 * BATCH:,} tokens" in line
    for rate in ("300,000", "240,000", "100,000", "80,000"):
        assert f"{rate} tokens/s, 30.0 GB" in out
    assert H100 in out and "abc123" in out and "10 units/hour" in out


def test_a_loss_gap_just_short_shows_enough_decimals(tmp_path, capsys):
    """A gap of 0.0299 printed as 0.030 next to "need at least 0.03: FAIL" reads as a contradiction."""
    pilot_runs(tmp_path, dense_eval=3.0, moe_eval=2.9701)
    assert main(["verdict", "--rate", "10"], work=tmp_path) == 1
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith(pilot.LOSS_NAME))
    assert "0.0299" in line and line.endswith("FAIL")


def test_verdict_refuses_an_unfinished_dense_run(tmp_path, capsys):
    """A training cell that stops early doesn't stop the notebook: the verdict must not judge it."""
    pilot_runs(tmp_path, dense_steps=10)
    assert main(["verdict", "--rate", "10"], work=tmp_path) == 2
    out = capsys.readouterr().out
    assert "Stopped:" in out and "pilot-dense" in out and "step 10" in out
    assert f"{10 * BATCH:,}" in out and f"{20 * BATCH:,}" in out
    assert "Pilot verdict" not in out


def test_verdict_refuses_a_half_run_moe_from_the_mirror(tmp_path, capsys):
    """A new machine fetches the MoE run's metrics from the mirror before that run has finished."""
    mirror = LocalStore(tmp_path / "mirror")
    pilot_runs(tmp_path / "other", moe_steps=12)
    mirror.upload(tmp_path / "other" / "pilot-moe" / "metrics.jsonl", "runs/pilot-moe/metrics.jsonl")
    work = tmp_path / "work"
    pilot_runs(work)
    (work / "pilot-moe" / "metrics.jsonl").unlink()
    assert main(["verdict", "--rate", "10"], store=mirror, work=work) == 2
    out = capsys.readouterr().out
    assert "Stopped:" in out and "pilot-moe" in out and "step 12" in out and "Pilot verdict" not in out


def test_verdict_needs_the_planned_lengths(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("FISHGPT_DATA_REPO", raising=False)
    pilot_runs(tmp_path)
    (tmp_path / "pilot" / "lengths.json").unlink()
    assert main(["verdict", "--rate", "10"], work=tmp_path) == 2
    out = capsys.readouterr().out
    assert "Stopped:" in out and "lengths.json" in out


def test_a_failing_pilot_returns_one(tmp_path, capsys):
    pilot_runs(tmp_path, fast=False)
    assert main(["verdict", "--rate", "10"], work=tmp_path) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "PASS" in out


def test_verdict_downloads_missing_runs_from_the_mirror(tmp_path, capsys):
    mirror = LocalStore(tmp_path / "mirror")
    pilot_runs(tmp_path / "other")
    for name in ("pilot-dense", "pilot-moe"):
        mirror.upload(tmp_path / "other" / name / "metrics.jsonl", f"runs/{name}/metrics.jsonl")
    for name in ("speeds.json", "lengths.json"):
        mirror.upload(tmp_path / "other" / "pilot" / name, f"runs/pilot/{name}")
    work = tmp_path / "fresh"
    assert main(["verdict", "--rate", "10"], store=mirror, work=work) == 0
    assert (work / "pilot-moe" / "metrics.jsonl").is_file()
    assert (work / "pilot" / "lengths.json").is_file()


def test_verdict_names_a_run_found_nowhere(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("FISHGPT_DATA_REPO", raising=False)
    assert main(["verdict", "--rate", "10"], work=tmp_path) == 2
    out = capsys.readouterr().out
    assert "Stopped:" in out and "pilot-dense" in out


def test_draw_makes_a_png(tmp_path):
    pilot.draw(run_lines(3.0, None), run_lines(2.9, 0.4), tmp_path / "p.png")
    assert (tmp_path / "p.png").read_bytes()[:4] == b"\x89PNG"


def test_speeds_are_reused_after_a_restart(tmp_path, capsys):
    """The controller's addition: speeds survive a Colab disconnect like lengths do."""
    import shutil

    store, work = LocalStore(tmp_path / "mirror"), tmp_path / "work"
    for name, rate in zip(pilot.MODELS, (300_000, 240_000, 100_000, 80_000)):
        speed_run(work, name, [10, 10, 10, rate, rate, rate])
    assert main(["speeds", "--mirror"], store=store, work=work) == 0
    first = json.loads((work / "pilot" / "speeds.json").read_text())
    shutil.rmtree(work)
    work.mkdir()
    capsys.readouterr()
    assert main(["speeds", "--mirror"], store=store, work=work) == 0
    assert "reusing" in capsys.readouterr().out
    assert json.loads((work / "pilot" / "speeds.json").read_text()) == first


def test_verdict_fetches_speeds_from_the_mirror(tmp_path):
    """The controller's addition: no local speeds.json, the store has it."""
    mirror = LocalStore(tmp_path / "mirror")
    work = tmp_path / "work"
    pilot_runs(work)
    mirror.upload(work / "pilot" / "speeds.json", "runs/pilot/speeds.json")
    (work / "pilot" / "speeds.json").unlink()
    assert main(["verdict", "--rate", "10"], store=mirror, work=work) == 0
    assert (work / "pilot" / "speeds.json").is_file()


def test_verdict_without_speeds_says_what_to_run(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("FISHGPT_DATA_REPO", raising=False)
    pilot_runs(tmp_path)
    (tmp_path / "pilot" / "speeds.json").unlink()
    assert main(["verdict", "--rate", "10"], work=tmp_path) == 2
    assert "speeds.json" in capsys.readouterr().out
