#!/usr/bin/env bash
# Python 3.12 environment for paperrag on a Kaggle GPU image (used by kgrun.toml).
# The image's own Python may be older than 3.12, so a separate uv environment is
# built. Its torch is the image's torch version and CUDA build (or 2.6 if the image's
# is older), installed from the PyTorch index, so it matches the image's GPU driver.
set -euo pipefail
V=/tmp/ftenv
if [ -x "$V/bin/paperrag" ]; then exit 0; fi

pip install -q uv
read -r TORCH INDEX < <(python3 - <<'PY'
try:
    import torch
    from packaging.version import Version
    ver, _, cuda = torch.__version__.partition("+")
    if Version(ver) < Version("2.6") or not cuda.startswith("cu"):
        ver, cuda = "2.6.0", "cu124"
except ImportError:
    ver, cuda = "2.6.0", "cu124"
print(ver, f"https://download.pytorch.org/whl/{cuda}")
PY
)
echo "torch $TORCH from $INDEX"
uv venv -q --python 3.12 "$V"
uv pip install -q --python "$V/bin/python" "torch==$TORCH" --index-url "$INDEX" ||
  uv pip install -q --python "$V/bin/python" "torch==2.6.0" \
    --index-url https://download.pytorch.org/whl/cu124
uv pip install -q --python "$V/bin/python" -e ".[finetune]"
"$V/bin/python" - <<'PY'
import sys, torch
assert torch.cuda.is_available(), "CUDA is not available in the fine-tuning environment"
print(sys.version.split()[0], torch.__version__, torch.cuda.get_device_name(0))
PY
