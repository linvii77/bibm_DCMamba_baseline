#!/bin/bash
# DCMamba ECCV conda env on XJTLU HPC

source /gpfs/spack/opt/linux-rocky8-icelake/gcc-8.5.0/miniconda3-22.11.1-l4fo6takdpx5xewhp463xsqr4jcd73dx/etc/profile.d/conda.sh

ENV_NAME=dcmamba_eccv

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Creating ${ENV_NAME} env (python 3.10)..."
    conda create -n "${ENV_NAME}" python=3.10 -y
fi
conda activate "${ENV_NAME}"

if [ ! -f "${CONDA_PREFIX}/.dcmamba_base_ready" ]; then
    echo "Installing base Python dependencies..."
    pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
    pip install -r requirements-hpc.txt
    touch "${CONDA_PREFIX}/.dcmamba_base_ready"
fi

if [ "${INSTALL_CUDA_EXTRAS:-0}" = "1" ] && [ ! -f "${CONDA_PREFIX}/.dcmamba_eccv_ready" ]; then
    echo "Installing prebuilt CUDA wheels (no compilation)..."
    pip install packaging ninja einops "transformers==4.38.2"
    pip install "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.4.0/causal_conv1d-1.4.0+cu118torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
    pip install "https://github.com/state-spaces/mamba/releases/download/v1.2.0.post1/mamba_ssm-1.2.0.post1+cu118torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
    python - <<'PY'
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
print('mamba_ssm import OK')
PY
    touch "${CONDA_PREFIX}/.dcmamba_eccv_ready"
fi

export ECCV_ROOT="${ECCV_ROOT:-/gpfs/work/aac/yuangluo22/SS-Net-eccv/ECCV}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

if [ "${SKIP_CUDA_CHECK:-0}" != "1" ]; then
    if [ ! -f "${CONDA_PREFIX}/.dcmamba_eccv_ready" ]; then
        echo "CUDA extras not installed yet; skip GPU verification."
    else
python - <<'PY'
import os
import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

assert torch.cuda.is_available(), 'CUDA not available'
print('dcmamba_eccv env OK | torch', torch.__version__, '| GPU', torch.cuda.get_device_name(0))
print('ECCV_ROOT =', os.environ.get('ECCV_ROOT'))
PY
    fi
else
    python - <<'PY'
import os
print('dcmamba_eccv base env ready (CUDA check skipped)')
print('ECCV_ROOT =', os.environ.get('ECCV_ROOT'))
PY
fi
