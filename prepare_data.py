"""Prepare fishgpt's training data, on Colab's CPU runtime (no GPU).

    !python -u prepare_data.py tokenize   # stage 1, a few hours; rerun the cell to resume after a disconnect
    !python -u prepare_data.py mix        # stage 2: shuffle, split into train/val, write the shards
    !python -u prepare_data.py chat       # the conversations for the chat stage
    !python -u prepare_data.py verify     # from a fresh runtime: check every file, show samples
    !python -u prepare_data.py cleanup    # verify, then delete tokenized/ for good (frees ~10 GB)

The dataset repo comes from FISHGPT_DATA_REPO and the token from HF_TOKEN, both set by the
notebook's setup cell. The token is never put on a command line or printed. Every command
except verify first checks that the token can write to the repo.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from fishgpt.data.chat import build_chat
from fishgpt.data.hub import HubError, HubStore, append_run_log, redact
from fishgpt.data.pretrain import stage1, stage2
from fishgpt.data.shards import VerifyError, verify

COMMANDS = ("tokenize", "mix", "chat", "verify", "cleanup")
WRITES = ("tokenize", "mix", "chat", "cleanup")
PLACEHOLDER = "YOUR-HF-USERNAME"
MIN_FREE_GB = 30


def default_work() -> Path:
    return Path("/content/work") if Path("/content").is_dir() else Path("data/work")


def main(argv: list[str], store=None, work: Path | None = None) -> int:
    if len(argv) != 1 or argv[0] not in COMMANDS:
        print("usage: python prepare_data.py " + " | ".join(COMMANDS))
        return 2
    command = argv[0]
    if store is None:
        repo = os.environ.get("FISHGPT_DATA_REPO")
        if not repo:
            print("Set FISHGPT_DATA_REPO (the setup cell does this)")
            return 2
        if PLACEHOLDER in repo:
            print(f"The setup cell still says {PLACEHOLDER}: put your Hugging Face username there and rerun it")
            return 2
    work = Path(work) if work is not None else default_work()
    work.mkdir(parents=True, exist_ok=True)
    if command in ("tokenize", "mix"):
        free = shutil.disk_usage(work).free / 1e9
        if free < MIN_FREE_GB:
            print(f"Only {free:.0f} GB free in {work}; {command} needs at least {MIN_FREE_GB} GB. "
                  "Use a fresh runtime, or free some disk.")
            return 2
    try:
        if store is None:
            store = HubStore(repo)
        if command in WRITES:
            store.check_write()  # now, not after an hour's work
        start = time.perf_counter()
        if command == "tokenize":
            done = stage1(store, work)
            append_run_log(store, work, "pretrain/run_log.json", {
                "command": "tokenize", "seconds": round(time.perf_counter() - start, 1),
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "inputs": done,
            })
        elif command == "mix":
            stage2(store, work)
        elif command == "chat":
            build_chat(store, work)
        elif command == "verify":
            print(verify(store, work))
        elif command == "cleanup":
            print(verify(store, work))
            print("\nverify passed; deleting tokenized/ (and its history) from the dataset repo")
            store.delete_folder("tokenized")
            print("done")
    except (HubError, VerifyError, FileNotFoundError) as e:
        print(f"\nStopped: {e}")
        return 1
    except Exception:  # noqa: BLE001 - show the whole traceback, with the token blanked out
        print("\nStopped by an unexpected error:\n" + redact(traceback.format_exc(), os.environ.get("HF_TOKEN")))
        return 1
    print(f"\n{command} finished in {(time.perf_counter() - start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
