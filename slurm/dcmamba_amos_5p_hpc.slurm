#!/bin/bash
#SBATCH --job-name=dcmamba_amos5p
#SBATCH --partition=gpua800
#SBATCH --qos=4a800
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=/gpfs/work/aac/zimuzhang2302/DCMamba-eccv/slurm_logs/%x_%j.out
#SBATCH --error=/gpfs/work/aac/zimuzhang2302/DCMamba-eccv/slurm_logs/%x_%j.err

set -euo pipefail
echo "===== DCMamba AMOS 5% start: $(date) on $(hostname) ====="
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"

source /etc/profile.d/modules.sh
module load miniconda3/22.11.1-gcc-8.5.0-l4fo6ta

ROOT=/gpfs/work/aac/zimuzhang2302/DCMamba-eccv
cd "$ROOT"
mkdir -p slurm_logs ../model_eccv_amos

INSTALL_CUDA_EXTRAS=1 source slurm/hpc_env.sh

WEIGHT_FILE="${ROOT}/pre_trained_weights/vmamba_tiny_e292.pth"
if [ ! -f "${WEIGHT_FILE}" ] || [ "$(stat -c%s "${WEIGHT_FILE}")" -lt 200000000 ]; then
    echo "ERROR: missing pretrained weight ${WEIGHT_FILE}"
    exit 1
fi
echo "Weight OK: $(stat -c%s "${WEIGHT_FILE}") bytes"

AMOS_DATA=/gpfs/work/aac/zimuzhang2302/AD_project/AMOS_data
python train_dcmamba.py \
  --dataset eccv_amos \
  --root_path "${AMOS_DATA}/npy" \
  --split_dir "${AMOS_DATA}/split_txts" \
  --split_labeled labeled_5p \
  --split_unlabeled unlabeled_5p \
  --num_classes 16 \
  --exp dcmamba_amos_5p \
  --max_iterations 20000 \
  --batch_size 24 \
  --labeled_bs 12 \
  --gpu 0 \
  --seed 1337

echo "===== DCMamba AMOS 5% done: $(date) ====="
