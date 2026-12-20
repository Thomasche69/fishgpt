"""Checkpoints: the whole training state, so a run can stop anywhere and carry on exactly.

Each checkpoint is one file, <folder>/ckpt-<step>.pt, and the newest `keep` are kept. It is
written under a temporary name and then renamed, so a crash mid-save never leaves a broken
file under a real name.

With a mirror (a Store: in practice a private Hugging Face repo), every checkpoint is also
uploaded as <prefix>/step-<step>/state.pt, together with any extra files (the metrics log).
Only the newest stays there; older ones are deleted, history included, so they don't fill the
repo. Uploads run in the background, so training doesn't wait for them. A run whose machine
disappears can then resume on a new one from the mirror.
"""

from __future__ import annotations

import os
import re
import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import torch

from ..data.hub import Store

MAX_MIRROR_FAILURES = 3  # in a row: then the run stops rather than train on unprotected
_LOCAL = re.compile(r"ckpt-(\d+)\.pt$")
_REMOTE = re.compile(r"/step-(\d+)/state\.pt$")


class MirrorError(RuntimeError):
    pass


class Checkpoints:
    def __init__(self, folder: Path, mirror: Store | None = None, prefix: str = "run", keep: int = 2,
                 log: Callable[[str], None] = print, hub_lock: threading.Lock | None = None):
        self.folder, self.mirror, self.prefix, self.keep, self.log = Path(folder), mirror, prefix, keep, log
        self._hub_lock = hub_lock
        self._worker = ThreadPoolExecutor(max_workers=1) if mirror is not None else None
        self._pending: tuple[Future, tuple] | None = None  # the upload in progress, and what it uploads
        self._failures = 0

    # ---- saving -----------------------------------------------------------------------------

    def save(self, state: dict, step: int, extra_files: list[Path] = ()) -> Path:
        """Write the checkpoint, drop old ones, and start uploading it to the mirror."""
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"ckpt-{step:07d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)
        for old in self._local()[self.keep:]:
            old.unlink(missing_ok=True)
        if self._worker is not None:
            self._collect()  # one upload at a time; this also reports the last one's result
            copies = []
            for extra in extra_files:  # a snapshot, so the upload never reads a half-written line
                copy = self.folder / f"{extra.name}.upload"
                shutil.copyfile(extra, copy)
                copies.append((copy, extra.name))
            job = (path, step, copies)
            self._pending = (self._worker.submit(self._push, *job), job)
        return path

    def wait(self, final: bool = False) -> None:
        """Finish any upload in progress. Raises MirrorError if the mirror has failed too often.
        final=True is for a session's last save, which no later save would retry: a failed
        upload is tried again at once, and if that fails too, MirrorError says so."""
        failed = self._collect(final)
        if final and failed is not None:
            try:
                self._push(*failed)
            except Exception as e:  # noqa: BLE001
                raise MirrorError(
                    f"the last checkpoint isn't on the mirror ({e}). It is safe in {self.folder}: keep this "
                    "machine and run the same command again, which uploads it again") from None
            self._failures = 0
            self.log("  uploaded on the second try")

    def _collect(self, final: bool = False) -> tuple | None:
        """Wait for the upload in progress. Returns what it was uploading if it failed."""
        if self._pending is None:
            return None
        (pending, job), self._pending = self._pending, None
        try:
            pending.result()
            self._failures = 0
            return None
        except Exception as e:  # noqa: BLE001 - any failure: the local copy still exists
            self._failures += 1
            if self._failures >= MAX_MIRROR_FAILURES:
                raise MirrorError(f"{MAX_MIRROR_FAILURES} checkpoint uploads in a row failed; the last: {e}") from None
            self.log(f"  mirror upload failed ({e}); the checkpoint is saved locally, "
                     + ("trying again now" if final else "trying again at the next save"))
            return job

    def _push(self, path: Path, step: int, extras: list[tuple[Path, str]]) -> None:
        def _do():
            self.mirror.upload(path, f"{self.prefix}/step-{step:07d}/state.pt")
            for local, name in extras:
                self.mirror.upload(local, f"{self.prefix}/{name}")
            for old in self._remote_steps():
                if old != step:
                    self.mirror.delete_folder(f"{self.prefix}/step-{old:07d}")

        if self._hub_lock is not None:
            with self._hub_lock:
                _do()
        else:
            _do()

    # ---- loading ----------------------------------------------------------------------------

    def load_latest(self) -> dict | None:
        """The newest checkpoint that loads: local first, then the mirror. None if there is none."""
        for path in self._local():
            try:
                return torch.load(path, map_location="cpu", weights_only=True)
            except Exception as e:  # noqa: BLE001 - a damaged file: try the one before
                self.log(f"  {path.name} doesn't load ({type(e).__name__}); trying an older checkpoint")
        if self.mirror is not None:
            for step in sorted(self._remote_steps(), reverse=True):
                self.log(f"  downloading step {step} from the mirror")
                local = self.mirror.download(f"{self.prefix}/step-{step:07d}/state.pt", self.folder / "mirror")
                return torch.load(local, map_location="cpu", weights_only=True)
        return None

    def _local(self) -> list[Path]:
        """Local checkpoints, newest first."""
        found = [(int(m.group(1)), p) for p in self.folder.glob("ckpt-*.pt") if (m := _LOCAL.search(p.name))]
        return [p for _, p in sorted(found, reverse=True)]

    def _remote_steps(self) -> list[int]:
        return [int(m.group(1)) for f in self.mirror.list_files(self.prefix) if (m := _REMOTE.search(f))]
