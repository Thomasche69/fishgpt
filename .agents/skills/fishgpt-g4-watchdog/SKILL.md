---
name: fishgpt-g4-watchdog
description: Acquire a Google Colab G4 (Blackwell) GPU, run sm_120 verification probes, and keep fishgpt pretraining healthy across disconnects, stalls, and restarts using scripts/g4_watchdog.py.
---

# FishGPT G4 Watchdog (Antigravity Remote Agent Skill)

Use `scripts/g4_watchdog.py` whenever checking on, acquiring, probing, or recovering a Google Colab **G4** training run for `fishgpt`.

## Environment Prerequisites (Remote Agent Project Settings > Environment)

- `COLAB_ADC_JSON_B64`: base64-encoded Google OAuth `authorized_user` JSON with `colaboratory`, `userinfo.email`, `cloud-platform`, and `openid` scopes (generated once by the user via `python3 scripts/g4_watchdog.py mint-auth`).
- `HF_TOKEN`: Hugging Face write token for `Thomasche/fishgpt-data`.
- `FISHGPT_DATA_REPO`: `Thomasche/fishgpt-data`.

**Strict security rules:**
- **Never** print, echo, log, or inspect the contents of `COLAB_ADC_JSON_B64`, `HF_TOKEN`, or `~/.config/gcloud/application_default_credentials.json`.
- **Never** stop or modify CPU/T4/L4 sessions or G4 sessions belonging to another `--run`.

## Commands

### 1. Read-only status check (0 CU impact)
```bash
python3 scripts/g4_watchdog.py status --run stage1-fish_l
```

### 2. One-shot G4 `sm_120` kernel check + throughput probe (~1–2 CU, auto-stops G4 when done)
```bash
python3 scripts/g4_watchdog.py probe --run g4-probe --min-cu 15
```
- If G4 capacity is busy, exits `0` with `STATUS: G4_UNAVAILABLE` (safe to retry on next tick).
- Once finished, uploads the full log to `runs/g4-probe/g4-probe-report.txt` on `Thomasche/fishgpt-data` and stops the G4 VM immediately.

### 3. Training watchdog tick (run every 15 minutes via Scheduled Automation)
```bash
python3 scripts/g4_watchdog.py tick \
  --run stage1-fish_l \
  --stage pretrain \
  --model fish_l \
  --data-prefix pretrain \
  --min-cu 15 \
  --stall-minutes 20 \
  -- \
  --seq-len 2048 --micro-batch 16 --batch-tokens 524288 \
  --lr-schedule constant --rope-theta 100000 --mtp-weight 0.3 \
  --isolate-docs --save-every-minutes 20
```

## Interpreting Watchdog Output

- `STATUS: HEALTHY` — Training is progressing normally and Colab's kernel idle timer was reset. No action needed.
- `STATUS: G4_UNAVAILABLE` — Colab temporarily has no G4 capacity. Exit quietly; the next 15-minute tick retries automatically.
- `STATUS: ACQUIRED_AND_LAUNCHED` / `STATUS: RESTARTED` — A fresh G4 was acquired or a stalled/exited run was relaunched cleanly from the latest checkpoint.
- `STATUS: DONE` — `runs/<run>/final.pt` is on Hugging Face and the G4 VM has been stopped. **Remind the user to disable the scheduled automation.**
- `STATUS: LOW_CU` — Account CU balance is below `--min-cu`; no new G4 was allocated. Alert the user to top up CU.
- `STATUS: FATAL_STOPPED` (exit code 1) — A non-transient error (OOM, NaN gradient, config mismatch, or repeated crashes without step progress) occurred. The watchdog already stopped the G4 VM to prevent wasted CU. Report the exact error tail to the user and do **not** blind-retry.
