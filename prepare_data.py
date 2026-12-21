"""Prepare fishgpt's training data, on Colab's CPU runtime (no GPU).

v1 (fish_s, 4.44B tokens — preserved for reproducibility):
    !python -u prepare_data.py tokenize
    !python -u prepare_data.py mix
    !python -u prepare_data.py chat
    !python -u prepare_data.py verify
    !python -u prepare_data.py cleanup

v2 (Fish-1000 on G4 — multi-source Base + WSD Annealing + dual-mode SmolTalk2/Glimmer SFT):
    !python -u prepare_data.py purge-v1                                 # archive v1 manifests to history/v1/, purge old pretrain/
    !python -u prepare_data.py tokenize-v2 --local-mix                  # ~16B tokens (use --scale 1.25 for ~20B)
    !python -u prepare_data.py mix-v2 --local-mix                       # shuffle locally, upload only final pretrain/ shards
    !python -u prepare_data.py anneal --local-mix                       # ~4B WSD decay shards -> anneal/
    !python -u prepare_data.py chat-v2 --extra-jsonl data/glimmer.jsonl # curated SmolTalk2 + Mac Studio Glimmer -> chat_v2/
    !python -u prepare_data.py pref                                     # SmolTalk2 preference pairs -> pref/
    !python -u prepare_data.py verify --pretrain-prefix pretrain --chat-prefix chat_v2
    !python -u prepare_data.py verify --pretrain-prefix anneal --no-chat
    !python -u prepare_data.py verify --pref-prefix pref --no-pretrain --no-chat

The dataset repo comes from FISHGPT_DATA_REPO and the token from HF_TOKEN, both set by the
notebook's setup cell. The token is never put on a command line or printed. Every command
except verify first checks that the token can write to the repo.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from fishgpt.data.chat import build_chat, build_chat_v2
from fishgpt.data.hub import HubError, HubStore, append_run_log, redact
from fishgpt.data.pref import build_pref
from fishgpt.data.pretrain import (
    SourceFile,
    archive_and_purge_v1,
    stage1,
    stage2,
    v2_anneal_inputs,
    v2_base_inputs,
)
from fishgpt.data.shards import VerifyError, verify

COMMANDS = ("tokenize", "mix", "chat", "verify", "cleanup",
            "purge-v1", "tokenize-v2", "mix-v2", "anneal", "chat-v2", "pref")
WRITES = ("tokenize", "mix", "chat", "cleanup",
          "purge-v1", "tokenize-v2", "mix-v2", "anneal", "chat-v2", "pref")
DISK_COMMANDS = ("tokenize", "mix", "tokenize-v2", "mix-v2", "anneal")
PLACEHOLDER = "YOUR-HF-USERNAME"
MIN_FREE_GB = 30


def default_work() -> Path:
    return Path("/content/work") if Path("/content").is_dir() else Path("data/work")


def _parse(argv: list[str]) -> argparse.Namespace | None:
    if not argv or argv[0] not in COMMANDS:
        return None
    p = argparse.ArgumentParser(prog="prepare_data.py", add_help=False)
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--local-mix", action="store_true")
    p.add_argument("--prefix", type=str, default=None)
    p.add_argument("--pretrain-prefix", type=str, default="pretrain")
    p.add_argument("--chat-prefix", type=str, default="chat")
    p.add_argument("--pref-prefix", type=str, default=None)
    p.add_argument("--no-pretrain", action="store_true")
    p.add_argument("--no-chat", action="store_true")
    p.add_argument("--extra-jsonl", type=Path, action="append", default=[])
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--max-think-tokens", type=int, default=800)
    p.add_argument("--allow-think", action="store_true")
    p.add_argument("--max-pairs", type=int, default=None)
    try:
        return p.parse_args(argv)
    except SystemExit:
        return None


def main(argv: list[str], store=None, work: Path | None = None) -> int:
    args = _parse(argv)
    if args is None:
        print("usage: python prepare_data.py " + " | ".join(COMMANDS))
        return 2
    command = args.command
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
    if command in DISK_COMMANDS:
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
            pre_p = None if args.no_pretrain else args.pretrain_prefix
            chat_p = None if args.no_chat else args.chat_prefix
            print(verify(store, work, pretrain_prefix=pre_p, chat_prefix=chat_p, pref_prefix=args.pref_prefix))
        elif command == "cleanup":
            pre_p = None if args.no_pretrain else args.pretrain_prefix
            chat_p = None if args.no_chat else args.chat_prefix
            print(verify(store, work, pretrain_prefix=pre_p, chat_prefix=chat_p, pref_prefix=args.pref_prefix))
            print("\nverify passed; deleting tokenized/ (and its history) from the dataset repo")
            store.delete_folder("tokenized")
            print("done")
        elif command == "purge-v1":
            archived = archive_and_purge_v1(store, work)
            print(f"v1 purge complete; archived manifests: {archived or 'none found'}")
        elif command == "tokenize-v2":
            inputs = v2_base_inputs(args.scale)
            done = stage1(store, work, inputs=inputs, upload=not args.local_mix)
            prefix = args.prefix or "pretrain"
            append_run_log(store, work, f"{prefix}/run_log.json", {
                "command": "tokenize-v2", "scale": args.scale, "local_mix": args.local_mix,
                "seconds": round(time.perf_counter() - start, 1),
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "inputs": done,
            })
        elif command == "mix-v2":
            inputs = v2_base_inputs(args.scale)
            prefix = args.prefix or "pretrain"
            stage2(store, work, inputs=inputs, prefix=prefix, local_tokenized=args.local_mix)
        elif command == "anneal":
            inputs = list(v2_anneal_inputs(args.scale))
            for jp in args.extra_jsonl:
                inputs.append(SourceFile("glimmer-distill", "local", "local", str(jp), kind="jsonl", max_tokens=args.max_seq_len))
            prefix = args.prefix or "anneal"
            stage1(store, work, inputs=inputs, upload=not args.local_mix)
            stage2(store, work, inputs=inputs, prefix=prefix, local_tokenized=args.local_mix)
        elif command == "chat-v2":
            prefix = args.prefix or "chat_v2"
            build_chat_v2(
                store,
                work,
                extra_jsonl=args.extra_jsonl,
                max_seq_len=args.max_seq_len,
                max_think_tokens=args.max_think_tokens,
                allow_think=args.allow_think,
                prefix=prefix,
            )
        elif command == "pref":
            prefix = args.prefix or "pref"
            build_pref(
                store,
                work,
                extra_jsonl=args.extra_jsonl,
                max_seq_len=args.max_seq_len,
                max_think_tokens=args.max_think_tokens,
                allow_think=args.allow_think,
                max_pairs=args.max_pairs,
                prefix=prefix,
            )
    except (HubError, VerifyError, FileNotFoundError, ValueError) as e:
        print(f"\nStopped: {e}")
        return 1
    except Exception:  # noqa: BLE001 - show the whole traceback, with the token blanked out
        print("\nStopped by an unexpected error:\n" + redact(traceback.format_exc(), os.environ.get("HF_TOKEN")))
        return 1
    print(f"\n{command} finished in {(time.perf_counter() - start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
