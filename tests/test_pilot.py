"""The pilot report: speeds, run lengths and the verdict, on synthetic metrics (no GPU, no Hub)."""

import json

import pytest

from fishgpt.data.hub import LocalStore
from fishgpt.train import pilot
from fishgpt.train.pilot import PilotError
from pilot_report import main

BATCH = 2**19


def write_metrics(folder, lines):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def speed_run(work, model, rates, memory=20.0):
    write_metrics(work / f"speed-{model}", [{"step": i + 1, "loss": 5.0, "tokens_per_s": r, "memory_gb": memory}
                                            for i, r in enumerate(rates)])


def speeds(small=300_000, small_moe=240_000, medium=100_000, medium_moe=80_000):
    def one(rate):
        return {"tokens_per_s": rate, "memory_gb": 30.0}
    return {"fish_s": one(small), "fish_s_moe": one(small_moe), "fish_m": one(medium), "fish_m_moe": one(medium_moe)}


def run_lines(final_eval, min_share=0.4, steps=20):
    """Train lines for `steps` steps (MoE fields when min_share is given) and two eval lines."""
    lines = []
    for step in range(1, steps + 1):
        line = {"step": step, "loss": 4.0, "tokens_per_s": 1000.0}
        if min_share is not None:
            line.update(balance_loss=1.0, expert_min_share=min_share, expert_max_share=0.9)
        lines.append(line)
    lines.append({"step": 10, "eval_loss": final_eval + 0.5, "minutes": 5.0})
    lines.append({"step": steps, "eval_loss": final_eval, "minutes": 10.0})
    return lines


def pilot_runs(work, dense_eval=3.0, moe_eval=2.9, min_share=0.4, fast=True):
    write_metrics(work / "pilot-dense", run_lines(dense_eval, None))
    write_metrics(work / "pilot-moe", run_lines(moe_eval, min_share))
    (work / "pilot").mkdir(parents=True, exist_ok=True)
    (work / "pilot" / "speeds.json").write_text(json.dumps(speeds(medium_moe=80_000 if fast else 69_000)))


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
    mirror.upload(tmp_path / "other" / "pilot" / "speeds.json", "runs/pilot/speeds.json")
    work = tmp_path / "fresh"
    assert main(["verdict", "--rate", "10"], store=mirror, work=work) == 0
    assert (work / "pilot-moe" / "metrics.jsonl").is_file()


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
