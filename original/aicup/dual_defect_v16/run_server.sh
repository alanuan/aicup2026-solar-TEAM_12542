#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>.server.lock
flock -n 9 || { echo "這個目錄已有作業執行中。"; exit 1; }
sha256sum --check --quiet SHA256SUMS.txt

python_bin="${PYTHON_BIN:-python3}"
has_stack() {
    "$1" - <<'PY'
import cv2, numpy, shapely, torch, torchvision
from transformers import Dinov2Model
assert torch.cuda.is_available()
PY
}
if ! has_stack "$python_bin" >/dev/null 2>&1; then
    prior_python=../crack_7b_ab/.venv/bin/python
    if [[ -z "${PYTHON_BIN:-}" && -x "$prior_python" ]] && has_stack "$prior_python" >/dev/null 2>&1; then
        python_bin="$prior_python"
    else
        if [[ ! -x .server-venv/bin/python ]]; then
            "$python_bin" -m venv --system-site-packages .server-venv
        fi
        python_bin=.server-venv/bin/python
        if ! "$python_bin" -c 'import torch, torchvision; assert torch.cuda.is_available()' >/dev/null 2>&1; then
            "$python_bin" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
        fi
        "$python_bin" -m pip install 'transformers==4.57.6' 'shapely>=2,<3' 'opencv-python-headless>=4.9,<5' 'numpy>=1.26,<2.3' safetensors
    fi
fi
has_stack "$python_bin"
mkdir -p work_dinov2
model_args=()
if [[ -n "${MODEL_PATH:-}" ]]; then model_args+=(--base-model "$MODEL_PATH"); fi
if [[ -n "${LARGE_MODEL_PATH:-}" ]]; then model_args+=(--large-model "$LARGE_MODEL_PATH"); fi
if [[ "${BASE_ONLY:-0}" == "1" ]]; then model_args+=(--base-only); fi
"$python_bin" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
"$python_bin" -u compare_gpu.py --batch "${BATCH:-32}" "${model_args[@]}" 2>&1 | tee work_dinov2/run.log
echo "請傳回 work_dinov2/v16_dinov2_results.zip"
