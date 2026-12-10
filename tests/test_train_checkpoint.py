"""Checks for training checkpoints (fishgpt/train/checkpoint.py)."""

import pytest
import torch

from fishgpt.data.hub import LocalStore
from fishgpt.train.checkpoint import Checkpoints, MirrorError


def state(step):
    return {"step": step, "model": {"w": torch.full((3,), float(step))}, "loader": {"epoch": 0, "offset": step * 8},
            "rng": torch.get_rng_state(), "config": {"lr": 0.002, "name": "fish_s", "warmup": None}}


def test_save_then_load_latest_gives_back_the_same_state(tmp_path):
    ckpt = Checkpoints(tmp_path / "out")
    assert ckpt.load_latest() is None
    path = ckpt.save(state(5), step=5)
    assert path.name == "ckpt-0000005.pt"
    got = ckpt.load_latest()
    assert got["step"] == 5 and torch.equal(got["model"]["w"], torch.full((3,), 5.0))
    assert got["loader"] == {"epoch": 0, "offset": 40} and got["config"]["warmup"] is None
    assert torch.equal(got["rng"], state(5)["rng"])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["ckpt-0000005.pt"]  # no temporary files left


def test_only_the_newest_checkpoints_are_kept(tmp_path):
    ckpt = Checkpoints(tmp_path / "out", keep=2)
    for step in (1, 2, 3, 4):
        ckpt.save(state(step), step=step)
    assert sorted(p.name for p in (tmp_path / "out").glob("ckpt-*.pt")) == ["ckpt-0000003.pt", "ckpt-0000004.pt"]
    assert ckpt.load_latest()["step"] == 4


def test_a_damaged_newest_checkpoint_falls_back_to_the_one_before(tmp_path):
    ckpt = Checkpoints(tmp_path / "out", keep=2)
    ckpt.save(state(1), step=1)
    newest = ckpt.save(state(2), step=2)
    newest.write_bytes(newest.read_bytes()[:100])  # cut short, as a disconnect mid-sync could
    messages = []
    assert Checkpoints(tmp_path / "out", log=messages.append).load_latest()["step"] == 1
    assert any("ckpt-0000002.pt" in m for m in messages)


def test_the_mirror_keeps_only_the_newest_and_a_new_machine_resumes_from_it(tmp_path):
    mirror = LocalStore(tmp_path / "hub")
    metrics = tmp_path / "out" / "metrics.jsonl"
    ckpt = Checkpoints(tmp_path / "out", mirror=mirror, prefix="pretrain-fish_s")
    for step in (10, 20, 30):
        metrics.parent.mkdir(exist_ok=True)
        metrics.write_text(f'{{"step": {step}}}\n')
        ckpt.save(state(step), step=step, extra_files=[metrics])
    ckpt.wait()
    assert mirror.list_files("pretrain-fish_s") == ["pretrain-fish_s/metrics.jsonl", "pretrain-fish_s/step-0000030/state.pt"]
    fresh = Checkpoints(tmp_path / "new-machine", mirror=mirror, prefix="pretrain-fish_s")
    got = fresh.load_latest()
    assert got["step"] == 30 and torch.equal(got["model"]["w"], torch.full((3,), 30.0))


class BrokenStore(LocalStore):
    def upload(self, local, path):
        raise OSError("the Hub is down")


def test_a_failing_mirror_warns_twice_then_stops_the_run(tmp_path):
    messages = []
    ckpt = Checkpoints(tmp_path / "out", mirror=BrokenStore(tmp_path / "hub"), log=messages.append)
    for step in (1, 2, 3):
        ckpt.save(state(step), step=step)  # a failed upload shows up at the next save
    assert sum("mirror upload failed" in m for m in messages) == 2
    with pytest.raises(RuntimeError, match="3 checkpoint uploads in a row failed"):
        ckpt.wait()
    assert (tmp_path / "out" / "ckpt-0000003.pt").exists()  # the local copies are still there


class FlakyStore(LocalStore):
    """Fails the first `failures` uploads, then works."""

    def __init__(self, root, failures):
        super().__init__(root)
        self.failures = failures

    def upload(self, local, path):
        if self.failures > 0:
            self.failures -= 1
            raise OSError("the Hub is down")
        super().upload(local, path)


def test_a_last_upload_that_fails_is_tried_again_at_once(tmp_path):
    mirror = FlakyStore(tmp_path / "hub", failures=1)
    ckpt = Checkpoints(tmp_path / "out", mirror=mirror, prefix="run", log=lambda m: None)
    ckpt.save(state(5), step=5)
    ckpt.wait(final=True)  # no later save would retry it
    assert mirror.list_files("run") == ["run/step-0000005/state.pt"]


def test_a_last_upload_that_keeps_failing_stops_with_an_explanation(tmp_path):
    ckpt = Checkpoints(tmp_path / "out", mirror=BrokenStore(tmp_path / "hub"), log=lambda m: None)
    ckpt.save(state(5), step=5)
    with pytest.raises(MirrorError, match="isn't on the mirror"):
        ckpt.wait(final=True)
    assert (tmp_path / "out" / "ckpt-0000005.pt").exists()
