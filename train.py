"""Train fishgpt: pretraining, SFT chat, and Stage 4 preference alignment. Meant for a Colab GPU.

    !python -u train.py pretrain --model fish_s --mirror
    !python -u train.py chat --model fish_s --init-from runs/pretrain-fish_s/final.pt --mirror
    !python -u train.py align --model fish_l --data-prefix pref --init-from runs/stage3-fish_l/final.pt --mirror

The data comes from the dataset repo in FISHGPT_DATA_REPO (prepare_data.py made it), read with
the token in HF_TOKEN; the notebook's setup cell sets both. Every TrainConfig / AlignConfig setting
has a flag (--lr, --micro-batch, --max-minutes, ...): see --help.

Stopping is safe. Run the same command again and it carries on from the newest checkpoint in
--out. With --mirror, the newest checkpoint is also kept in the dataset repo under
runs/<run>/, so a run can carry on from a new machine, and --init-from can name a file there.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import threading
import time
import traceback
import typing
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from fishgpt.config import fish_l, fish_m, fish_m_moe, fish_s, fish_s_moe, saved_config
from fishgpt.data.hub import HubError, HubStore, redact
from fishgpt.data.shards import VerifyError, fetch, load_manifest, read_tokens
from fishgpt.data.tokenizer import EOS_ID, IM_END_ID, IM_START_ID, decode, encode
from fishgpt.generate import generate
from fishgpt.kernels.gated_delta import fla_available
from fishgpt.model import FishGPT, liger_available
from fishgpt.train.align import ALIGN_LOSSES, AlignConfig, PrefStream, align_train, collate_pref_batches
from fishgpt.train.checkpoint import Checkpoints, MirrorError
from fishgpt.train.loader import ChatStream, PretrainStream, ShardPrefetcher
from fishgpt.train.loop import TrainConfig, autocast, train
from prepare_data import PLACEHOLDER, default_work

PRESETS = {"fish_s": fish_s, "fish_m": fish_m, "fish_l": fish_l,
           "fish_s_moe": fish_s_moe, "fish_m_moe": fish_m_moe}
# Where chat and alignment start from differs from pretraining: a trained model, a smaller dataset.
STAGE_DEFAULTS = {
    "pretrain": {},
    "chat": {"epochs": 2.0, "lr": 3e-4, "warmup_steps": 50, "eval_every": 100},
    "align": {
        "epochs": 1.0, "lr": 1e-5, "weight_decay": 0.01, "warmup_steps": 50,
        "eval_every": 100, "seq_len": 4096, "micro_batch": 4, "batch_tokens": 65536,
        "isolate_docs": True, "save_every_minutes": 20.0,
    },
}
PRETRAIN_PROMPTS = ("The capital of France is", "Photosynthesis is the process by which", "Once upon a time,")
CHAT_PROMPTS = ("Hi! How are you today?", "What is the capital of France?", "Write a haiku about the sea.")
SAMPLE_TOKENS = 40
DEFAULT_NOTES = {"compile": "default: on with a GPU, off otherwise"}


# ---- settings ---------------------------------------------------------------------------------


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train.py", description="Train fishgpt (see the top of train.py).")
    p.add_argument("stage", choices=("pretrain", "chat", "align"))
    p.add_argument("--model", choices=sorted(PRESETS), default="fish_s")
    p.add_argument("--run", help="the run's name (default <stage>-<model>): names --out and the mirror folder")
    p.add_argument("--out", help="folder for checkpoints, logs and final.pt (default runs/<run>, /content/runs/<run> on Colab)")
    p.add_argument("--mirror", nargs="?", const="", metavar="REPO",
                   help="also keep the newest checkpoint on Hugging Face, in runs/<run>/ of REPO (default: the dataset repo)")
    p.add_argument("--init-from", metavar="FILE", help="start from these weights (a final.pt or checkpoint, here or on the mirror)")
    p.add_argument("--data-prefix", metavar="NAME", help="dataset folder in the Hub repo (default: pretrain, chat, or pref; e.g. anneal, chat_v2)")
    p.add_argument("--rope-theta", type=float, default=None, help="override preset rope_theta (e.g. 100000 for 2k pretraining)")
    p.add_argument("--router-z-loss-coef", type=float, default=None, help="override MoE router z-loss weight (e.g. 0.001)")
    p.add_argument("--align-loss", choices=ALIGN_LOSSES, default=argparse.SUPPRESS,
                   help="Stage 4 alignment objective: simpo (default, ref-free), dpo, or apo_zero")
    p.add_argument("--beta", type=float, default=argparse.SUPPRESS,
                   help="alignment temperature (default 2.0 for simpo, 0.1 for dpo / apo_zero)")
    p.add_argument("--gamma", type=float, default=argparse.SUPPRESS,
                   help="SimPO target reward margin (default 0.5)")
    p.add_argument("--nll-weight", type=float, default=argparse.SUPPRESS,
                   help="chosen-response NLL anchor weight for alignment (default 0.1; 0 disables)")
    p.add_argument("--device", help="cuda, mps or cpu (default: cuda if there is one)")
    p.add_argument("--no-samples", action="store_true", help="don't write sample text at each evaluation")
    hints = typing.get_type_hints(TrainConfig)
    for f in fields(TrainConfig):
        if f.name == "stage":
            continue
        kind = next((a for a in typing.get_args(hints[f.name]) if a is not type(None)), hints[f.name])
        chat = STAGE_DEFAULTS["chat"].get(f.name)
        help = DEFAULT_NOTES.get(f.name, f"default {f.default}") + (f" ({chat} for chat)" if chat is not None else "")
        flag = "--" + f.name.replace("_", "-")
        if kind is bool:
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS, help=help)
        else:
            p.add_argument(flag, type=kind, default=argparse.SUPPRESS, metavar=kind.__name__.upper(), help=help)
    return p.parse_args(argv)


def train_config(args: argparse.Namespace) -> TrainConfig | AlignConfig:
    cls = AlignConfig if args.stage == "align" else TrainConfig
    given = {f.name: getattr(args, f.name) for f in fields(cls) if hasattr(args, f.name) and f.name != "stage"}
    return cls(stage=args.stage, **{**STAGE_DEFAULTS[args.stage], **given})


def default_out(run: str) -> Path:
    return Path("/content/runs" if Path("/content").is_dir() else "runs") / run


class Log:
    """Print, and keep a copy in a file."""

    def __init__(self, path: Path):
        self.path = path

    def __call__(self, text: str) -> None:
        print(text, flush=True)
        with open(self.path, "a") as f:
            f.write(text + "\n")


# ---- data -------------------------------------------------------------------------------------


def pretrain_data(
    store, work: Path, cfg: TrainConfig, log, data_prefix: str = "pretrain", hub_lock: threading.Lock | None = None
) -> tuple[PretrainStream, list, ShardPrefetcher | None]:
    splits = load_manifest(store, work, data_prefix)["splits"]
    train_shards = splits["train"]["shards"]
    val_shards = splits["val"]["shards"]

    prefetch = cfg.prefetch_shards
    if prefetch is None:
        prefetch = 3 if len(train_shards) > 20 else 0

    prefetcher: ShardPrefetcher | None = None
    if prefetch > 0:
        log(f"{data_prefix} train: {len(train_shards)} shards ({sum(s['tokens'] for s in train_shards) * 2 / 1e9:.1f} GB) "
            f"— prefetching {prefetch} shards at a time on demand")
        prefetcher = ShardPrefetcher(store, work, train_shards, prefetch=prefetch, hub_lock=hub_lock)
        train_stream = PretrainStream(
            [s["tokens"] for s in train_shards], prefetcher.fetch, cfg.seq_len, cfg.micro_batch,
            return_doc_ids=cfg.isolate_docs,
        )
    else:
        log(f"downloading and checking the {data_prefix} train data: {len(train_shards)} shards, "
            f"{sum(s['tokens'] for s in train_shards) * 2 / 1e9:.1f} GB")
        paths = []
        for i, shard in enumerate(train_shards, 1):
            paths.append(fetch(store, work, shard))
            if i % 10 == 0 and i < len(train_shards):
                log(f"  {i}/{len(train_shards)}")
        train_stream = PretrainStream(
            [s["tokens"] for s in train_shards], lambda i: paths[i], cfg.seq_len, cfg.micro_batch,
            return_doc_ids=cfg.isolate_docs,
        )

    log(f"downloading and checking the {data_prefix} val data: {len(val_shards)} shards, "
        f"{sum(s['tokens'] for s in val_shards) * 2 / 1e9:.1f} GB")
    val_paths = [fetch(store, work, s) for s in val_shards]
    val = PretrainStream(
        [s["tokens"] for s in val_shards], lambda i: val_paths[i], cfg.seq_len, cfg.micro_batch,
        return_doc_ids=cfg.isolate_docs,
    )
    n = min(cfg.eval_batches, val.tokens_per_epoch // val.batch)
    evals = [val.next_batch() for _ in range(n)]
    log(f"{data_prefix} data: {train_stream.tokens_per_epoch / 1e9:.2f}B tokens per epoch in "
        f"{len(train_shards)} shards; evaluating on {n * val.batch:,} held-out tokens")
    return train_stream, evals, prefetcher


def chat_split(store, work: Path, entry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = {Path(f["file"]).name.split(".", 1)[1]: fetch(store, work, f) for f in entry["files"]}
    return read_tokens(paths["tokens.bin"]), read_tokens(paths["mask.bin"], np.uint8), np.load(paths["offsets.npy"])


def chat_data(
    store, work: Path, cfg: TrainConfig, log, data_prefix: str = "chat", hub_lock: threading.Lock | None = None
) -> tuple[ChatStream, list, None]:
    splits = load_manifest(store, work, data_prefix)["splits"]
    train_stream = ChatStream(
        *chat_split(store, work, splits["train"]), cfg.seq_len, cfg.micro_batch,
        seed=cfg.seed, return_doc_ids=cfg.isolate_docs,
    )
    # Evaluation: a fixed random set of packed test rows, in batches of up to micro_batch rows.
    one = ChatStream(
        *chat_split(store, work, splits["test"]), cfg.seq_len, rows=1,
        seed=cfg.seed, return_doc_ids=cfg.isolate_docs,
    )
    rows = [one.next_batch() for _ in range(min(len(one.packs), cfg.eval_batches * cfg.micro_batch))]
    evals = [tuple(torch.cat(part) for part in zip(*rows[i:i + cfg.micro_batch]))
             for i in range(0, len(rows), cfg.micro_batch)]
    log(f"{data_prefix} data: {len(train_stream.packs):,} packed rows of {cfg.seq_len} ({train_stream.tokens_per_epoch / 1e6:.0f}M "
        f"tokens per epoch); {train_stream.truncated:,} conversations longer than a row keep only their start; "
        f"evaluating on {len(rows):,} test rows")
    return train_stream, evals, None


def pref_split(store, work: Path, entry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths = {Path(f["file"]).name.split(".", 1)[1]: fetch(store, work, f) for f in entry["files"]}
    return (
        read_tokens(paths["chosen.tokens.bin"]),
        read_tokens(paths["chosen.mask.bin"], np.uint8),
        np.load(paths["chosen.offsets.npy"]),
        read_tokens(paths["rejected.tokens.bin"]),
        read_tokens(paths["rejected.mask.bin"], np.uint8),
        np.load(paths["rejected.offsets.npy"]),
    )


def pref_data(
    store, work: Path, cfg: AlignConfig, log, data_prefix: str = "pref", hub_lock: threading.Lock | None = None
) -> tuple[PrefStream, list, None]:
    splits = load_manifest(store, work, data_prefix)["splits"]
    train_stream = PrefStream(*pref_split(store, work, splits["train"]), cfg.seq_len, cfg.micro_batch, seed=cfg.seed)
    one = PrefStream(*pref_split(store, work, splits["test"]), cfg.seq_len, rows=1, seed=cfg.seed)
    rows = [one.next_batch() for _ in range(min(len(one.packs), cfg.eval_batches * cfg.micro_batch))]
    evals = [collate_pref_batches(rows[i:i + cfg.micro_batch]) for i in range(0, len(rows), cfg.micro_batch)]
    log(f"{data_prefix} data: {train_stream.num_pairs:,} pairs in {len(train_stream.packs):,} packed rows of {cfg.seq_len} "
        f"({train_stream.tokens_per_epoch / 1e6:.0f}M tok/side per epoch); {train_stream.truncated:,} truncated; "
        f"evaluating on {len(rows):,} test rows ({sum(b.n_pairs for b in evals):,} pairs)")
    return train_stream, evals, None


# ---- the model ------------------------------------------------------------------------------


def init_from(source: str, mirror, out: Path, model: FishGPT, log) -> None:
    path = Path(source)
    if not path.is_file():
        if mirror is None or not mirror.exists(source):
            raise FileNotFoundError(f"--init-from {source}: no such file" + (", here or on the mirror" if mirror else ""))
        path = mirror.download(source, out / "init")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    mine = asdict(model.config)
    theirs = saved_config(saved["model_config"])
    drop_mtp = theirs.get("mtp_num_layers", 0) > 0 and mine.get("mtp_num_layers", 0) == 0
    # Non-structural hyperparameters that may legitimately change between stages (e.g. ABF context
    # extension changing rope_theta, or toggling router z-loss / discarding the MTP head for SFT).
    allowed = {"rope_theta", "router_aux_loss_coef", "router_z_loss_coef"} | ({"mtp_num_layers"} if drop_mtp else set())
    bad = [k for k in sorted(mine) if theirs.get(k) != mine.get(k) and k not in allowed]
    if bad:
        differ = ", ".join(f"{k} {theirs.get(k)} there, {mine.get(k)} here" for k in bad)
        hint = " (MTP layers exist only with --mtp-weight above 0)" if "mtp_num_layers" in bad else ""
        raise ValueError(f"--init-from {source} holds a different model: {differ}{hint}")
    weights = saved["model"]
    notes = []
    if drop_mtp:
        weights = {k: v for k, v in weights.items() if not k.startswith("mtp.")}
        notes.append("dropped MTP head")
    for k in ("rope_theta", "router_aux_loss_coef", "router_z_loss_coef"):
        if theirs.get(k) != mine.get(k):
            notes.append(f"{k} {theirs.get(k)} -> {mine.get(k)}")
    model.load_state_dict(weights)
    loss = saved.get("eval_loss")
    note_str = f" ({', '.join(notes)})" if notes else ""
    log(f"initial weights from {source} (step {saved['step']:,}" + (f", eval loss {loss:.4f})" if loss else ")") +
        f"{note_str}; a checkpoint of this run, if there is one, still comes first")


def prompt_ids(stage: str, text: str) -> list[int]:
    """Text to continue; for chat, a user turn and the start of the reply (as fishgpt.data.chat renders them)."""
    if stage == "pretrain":
        return encode([text])[0]
    user, newline, header = encode([f"user\n{text}", "\n", "assistant\n"])
    return [IM_START_ID, *user, IM_END_ID, *newline, IM_START_ID, *header]


def sampler(stage: str, device: torch.device):
    """A few greedy continuations, to read alongside the eval loss."""

    def samples(model) -> list[str]:
        model.eval()
        texts = []
        try:
            for text in PRETRAIN_PROMPTS if stage == "pretrain" else CHAT_PROMPTS:
                ids = prompt_ids(stage, text)
                end = EOS_ID if stage == "pretrain" else IM_END_ID
                with autocast(device):
                    new = generate(model, torch.tensor([ids], device=device), SAMPLE_TOKENS, eos_token_id=end)[0, len(ids):]
                new = new.tolist()
                new = new[:new.index(end)] if end in new else new
                texts.append(text + decode(new) if stage == "pretrain" else f"{text} -> {decode(new)}")
        finally:
            model.train()
        return texts

    return samples


def restore_metrics(mirror, prefix: str, out: Path) -> None:
    """On a new machine, bring the run's metrics so far, so the log carries on where it was."""
    metrics = out / "metrics.jsonl"
    if mirror is not None and not metrics.exists() and mirror.exists(f"{prefix}/metrics.jsonl"):
        downloaded = mirror.download(f"{prefix}/metrics.jsonl", out / "mirror-metrics")
        metrics.write_bytes(downloaded.read_bytes())


# ---- the command ----------------------------------------------------------------------------


def main(argv: list[str], store=None, work: Path | None = None, model_config=None, mirror=None) -> int:
    args = parse(argv)
    if store is None:
        repo = os.environ.get("FISHGPT_DATA_REPO")
        if not repo:
            print("Set FISHGPT_DATA_REPO (the setup cell does this)")
            return 2
        if PLACEHOLDER in repo:
            print(f"The setup cell still says {PLACEHOLDER}: put your Hugging Face username there and rerun it")
            return 2
    try:
        cfg = train_config(args)
    except ValueError as e:
        print(f"Stopped: {e}")
        return 2
    model_name = args.model if model_config is None else "custom"
    data_prefix = args.data_prefix or ("pref" if cfg.stage == "align" else cfg.stage)
    run = args.run or f"{cfg.stage}-{model_name}"
    prefix = f"runs/{run}"
    out = Path(args.out) if args.out else default_out(run)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "train.log")
    log(f"\n=== {datetime.now(timezone.utc).isoformat(timespec='seconds')}: train.py {' '.join(argv)}")
    work = Path(work) if work is not None else default_work()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    start = time.perf_counter()
    prefetcher: ShardPrefetcher | None = None
    try:
        if store is None:
            store = HubStore(repo)
        if mirror is None and args.mirror is not None:
            mirror = store if args.mirror == "" else HubStore(args.mirror)
            mirror.check_write()  # now, not at the first checkpoint
        if device.type == "cuda":
            from fishgpt.layers import varlen_attn_available

            torch.set_float32_matmul_precision("high")
            log(f"device: {torch.cuda.get_device_name(device)}")
            if not fla_available():
                log("fla-core isn't installed: the DeltaNet layers use the slower PyTorch version "
                    "(pip install fla-core==0.6.0)")
            if cfg.isolate_docs:
                can_varlen = varlen_attn_available() and torch.cuda.get_device_capability(device)[0] >= 8
                log("attention kernel: PyTorch varlen FlashAttention (doc-isolated, O(N) memory)" if can_varlen else
                    "attention kernel: dense-masked SDPA (doc-isolated)")
            if cfg.stage == "align":
                log(f"alignment objective: {cfg.align_loss} (chunked active-token response log-probs)")
            else:
                log("loss kernel: Liger fused linear cross-entropy" if liger_available() else
                    "loss kernel: checkpointed chunked cross-entropy (pip install liger-kernel for +10-15% speed)")
        else:
            log(f"device: {device} (float32: no bf16 autocast off CUDA)")

        torch.manual_seed(cfg.seed)
        overrides: dict = {}
        if args.rope_theta is not None:
            overrides["rope_theta"] = args.rope_theta
        if args.router_z_loss_coef is not None:
            overrides["router_z_loss_coef"] = args.router_z_loss_coef
        if model_config is None:  # the MTP layers only exist when they're trained
            overrides["mtp_num_layers"] = 1 if cfg.mtp_weight > 0 else 0
            model_config = PRESETS[args.model](**overrides)
        elif overrides:
            model_config = replace(model_config, **overrides)
        model = FishGPT(model_config)
        log(f"model: {model_name}, {model.num_params() / 1e6:.1f}M parameters")
        if args.init_from:
            init_from(args.init_from, mirror, out, model, log)

        ref_model = None
        if cfg.stage == "align" and cfg.needs_ref:
            if not args.init_from:
                raise ValueError(
                    f"--align-loss {cfg.align_loss} requires --init-from <sft-final.pt> as the frozen "
                    "reference model (or use --align-loss simpo, which is reference-free)"
                )
            # Snapshot BEFORE checkpoints.load_latest() so resumed runs keep the original SFT anchor.
            ref_model = copy.deepcopy(model)
            log(f"frozen reference model snapshotted from {args.init_from} for {cfg.align_loss.upper()}")

        hub_lock = threading.Lock()
        loader_fn = pretrain_data if cfg.stage == "pretrain" else (pref_data if cfg.stage == "align" else chat_data)
        stream, evals, prefetcher = loader_fn(store, work, cfg, log, data_prefix=data_prefix, hub_lock=hub_lock)
        restore_metrics(mirror, prefix, out)
        checkpoints = Checkpoints(out / "checkpoints", mirror, prefix=prefix, log=log, hub_lock=hub_lock)
        samples = None if args.no_samples else sampler(cfg.stage, device)
        if cfg.stage == "align":
            result = align_train(cfg, model, ref_model, stream, evals, checkpoints, out, device, samples=samples, log=log)
        else:
            result = train(cfg, model, stream, evals, checkpoints, out, device, samples=samples, log=log)
    except torch.OutOfMemoryError:
        log(f"\nStopped: the GPU ran out of memory with --micro-batch {cfg.micro_batch}. Try --micro-batch "
            f"{max(1, cfg.micro_batch // 2)} (gradient accumulation keeps the step the same size); a run that "
            "has already saved a checkpoint can't change it, so that needs a new --run and --out")
        return 1
    except (HubError, VerifyError, MirrorError, FileNotFoundError, ValueError, FloatingPointError) as e:
        log(f"\nStopped: {e}")
        return 1
    except Exception:  # noqa: BLE001 - show the whole traceback, with the token blanked out
        log("\nStopped by an unexpected error:\n" + redact(traceback.format_exc(), os.environ.get("HF_TOKEN")))
        return 1
    finally:
        if prefetcher is not None:
            prefetcher.close()
    log(f"{result['status']} after {(time.perf_counter() - start) / 60:.1f} min in this session")
    return 130 if result["status"] == "interrupted" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
