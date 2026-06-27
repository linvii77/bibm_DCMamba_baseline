#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export ECCV_ROOT="${ECCV_ROOT:-$HOME/Desktop/ECCV}"

# CUDA 12.x toolkit to match PyTorch 2.3+cu121
export CUDA_HOME=/usr/local/cuda-12.6
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$(python3 -c "import torch; print(torch.__file__.replace('__init__.py','lib'))" 2>/dev/null):${LD_LIBRARY_PATH:-}

python train_dcmamba.py \
  --dataset eccv_synapse \
  --root_path "${ECCV_ROOT}/Synapse" \
  --split_dir "${ECCV_ROOT}/synapse_splits" \
  --split_labeled labeled_20p \
  --split_unlabeled unlabeled_20p \
  --num_classes 14 \
  --exp dcmamba_eccv_20p \
  --max_iterations 20000 \
  --batch_size "${BATCH_SIZE:-16}" \
  --labeled_bs "${LABELED_BS:-8}" \
  --gpu 0 \
  --seed 1337
