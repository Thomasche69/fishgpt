#!/usr/bin/env bash
# Bootstrap an Antigravity Remote Agent cloud container for the fishgpt G4 Colab watchdog.
# Never prints secrets (COLAB_ADC_JSON_B64 / HF_TOKEN).
set -euo pipefail

if command -v uv >/dev/null 2>&1; then
  uv pip install --system -q google-colab-cli huggingface_hub pytest
else
  python3 -m pip install -q google-colab-cli huggingface_hub pytest
fi

if command -v pyenv >/dev/null 2>&1; then
  pyenv rehash
fi

if [ -n "${COLAB_ADC_JSON_B64:-}" ]; then
  mkdir -p "${HOME}/.config/gcloud"
  chmod 700 "${HOME}/.config/gcloud"
  python3 - <<'PY'
import base64, json, os, pathlib
raw = base64.b64decode(os.environ["COLAB_ADC_JSON_B64"].strip())
data = json.loads(raw)  # validate JSON without printing contents
if "type" not in data:
    data["type"] = "authorized_user"
dest = pathlib.Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f:
    json.dump(data, f)
print("Restored Colab ADC credentials to", dest)
PY
fi

colab version
