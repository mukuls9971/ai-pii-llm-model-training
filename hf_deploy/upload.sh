#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${HF_USERNAME:?Set HF_USERNAME to your Hugging Face username}"
: "${HF_TOKEN:?Set HF_TOKEN to a Hugging Face write token}"
: "${MODEL_REPO:?Set MODEL_REPO to the target model repo name}"
: "${MODEL_DIR:?Set MODEL_DIR to the exported model directory}"

SPACE_REPO="${SPACE_REPO:-}"
MODEL_CARD_PATH="${MODEL_CARD_PATH:-$SCRIPT_DIR/README_model.md}"
SPACE_CARD_PATH="${SPACE_CARD_PATH:-$SCRIPT_DIR/README_space.md}"
SPACE_APP_PATH="${SPACE_APP_PATH:-$SCRIPT_DIR/app.py}"
SPACE_REQUIREMENTS_PATH="${SPACE_REQUIREMENTS_PATH:-$SCRIPT_DIR/requirements_space.txt}"

export HF_TOKEN

python - <<'PY'
import os
from huggingface_hub import login

login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
PY

echo "Uploading model assets to ${HF_USERNAME}/${MODEL_REPO}"
hf repo create "${HF_USERNAME}/${MODEL_REPO}" --type model >/dev/null 2>&1 || true
hf upload "${HF_USERNAME}/${MODEL_REPO}" "${MODEL_DIR}" "." \
    --include "*.json" "*.safetensors" "*.model" "*.png" "*.txt" \
    --exclude "checkpoint-*" "analysis_artifacts.json"

if [ -f "${MODEL_CARD_PATH}" ]; then
    hf upload "${HF_USERNAME}/${MODEL_REPO}" "${MODEL_CARD_PATH}" "README.md"
fi

if [ -n "${SPACE_REPO}" ]; then
    echo "Uploading Space assets to ${HF_USERNAME}/${SPACE_REPO}"
    hf repo create "${HF_USERNAME}/${SPACE_REPO}" --type space --sdk gradio >/dev/null 2>&1 || true
    hf upload "${HF_USERNAME}/${SPACE_REPO}" "${SPACE_APP_PATH}" "app.py" --repo-type space
    hf upload "${HF_USERNAME}/${SPACE_REPO}" "${SPACE_REQUIREMENTS_PATH}" "requirements.txt" --repo-type space
    if [ -f "${SPACE_CARD_PATH}" ]; then
        hf upload "${HF_USERNAME}/${SPACE_REPO}" "${SPACE_CARD_PATH}" "README.md" --repo-type space
    fi
fi

echo "Model repo: https://huggingface.co/${HF_USERNAME}/${MODEL_REPO}"
if [ -n "${SPACE_REPO}" ]; then
    echo "Space repo: https://huggingface.co/spaces/${HF_USERNAME}/${SPACE_REPO}"
fi
