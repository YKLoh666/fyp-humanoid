#!/usr/bin/env bash
# On the remote machine, inside the unpacked bundle: a Python virtual environment with the pinned
# packages (requirements-train.txt; torch with CUDA if there is a GPU, else CPU), then the tests of the scene, the environments and
# the chain. Run once:
#
#   mkdir -p ~/fyp && tar -xzf ~/fyp_training_bundle.tar.gz -C ~/fyp && cd ~/fyp
#   bash scripts/remote_setup.sh
#
# Needs Python >= 3.11 (scipy 1.16). If the machine's python3 is older, uv
# (https://docs.astral.sh/uv/) is installed and provides Python 3.13.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/python ]; then
  if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null \
      && python3 -m venv .venv 2>/dev/null; then
    echo "virtual environment from $(python3 --version)"
  else
    if ! command -v uv >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
    fi
    rm -rf .venv
    uv venv --python 3.13 .venv
    .venv/bin/python -m ensurepip --upgrade
  fi
fi
. .venv/bin/activate
python -m pip install --upgrade pip
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  python -m pip install torch==2.8.0  # with CUDA: the SAC updates run on the GPU (scripts/run_chain.sh)
else
  python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
fi
python -m pip install -r requirements-train.txt

echo
echo "== tests =="
python -m unittest tests.test_arctic_chain tests.test_arctic_sequence_env tests.test_arctic_grasp_env

echo
echo "== machine =="
echo "CPUs: $(nproc)"
python -c "import torch; print('GPU for the learner:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')"
free -g | head -2
echo
echo "Ready. Start the training with:  bash scripts/run_chain.sh"
