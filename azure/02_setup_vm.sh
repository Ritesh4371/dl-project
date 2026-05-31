#!/usr/bin/env bash
# Run ONCE on the Azure GPU VM to install the Python environment.
# Usage (on the VM):  bash ~/dl_sem6_project/azure/02_setup_vm.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

echo "==> Updating apt and installing python venv tools"
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip

echo "==> Verifying NVIDIA driver"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi || echo "WARNING: nvidia-smi failed; the GPU driver extension may still be installing. Re-run in a minute."
else
    echo "WARNING: nvidia-smi not found yet. The GPU driver extension may still be installing."
fi

echo "==> Creating virtualenv at $REPO_DIR/.venv"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip

echo "==> Installing CUDA-enabled PyTorch"
# CUDA 12.1 wheels work on the Azure NVIDIA driver extension.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo "==> Installing remaining requirements (torch lines skipped; already installed)"
grep -viE '^(torch|torchvision)==' requirements.txt > /tmp/req_no_torch.txt
pip install -r /tmp/req_no_torch.txt

echo "==> Sanity check"
python -c "import torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"

echo ""
echo "Setup complete. To run jobs:  bash azure/03_run_jobs.sh"
