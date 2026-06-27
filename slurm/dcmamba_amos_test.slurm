#!/bin/bash
#SBATCH --job-name=dcmamba_amos_test
#SBATCH --partition=gpua800
#SBATCH --qos=4a800
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/work/aac/zimuzhang2302/DCMamba-eccv/slurm_logs/%x_%j.out
#SBATCH --error=/gpfs/work/aac/zimuzhang2302/DCMamba-eccv/slurm_logs/%x_%j.err

set -euo pipefail
echo "===== DCMamba AMOS test start: $(date) on $(hostname) ====="

ROOT=/gpfs/work/aac/zimuzhang2302/DCMamba-eccv
cd "$ROOT"
mkdir -p slurm_logs /gpfs/work/aac/zimuzhang2302/model_eccv_amos/prediction/dcmamba_amos_5p_post

source slurm/hpc_env.sh

python test.py \
  --dataset eccv_amos \
  --root_path /gpfs/work/aac/zimuzhang2302/AD_project/AMOS_data/npy \
  --split_dir /gpfs/work/aac/zimuzhang2302/AD_project/AMOS_data/split_txts \
  --split_test test \
  --exp dcmamba_amos_5p \
  --num_classes 16 \
  --iteration 20000 \
  --network mambaunet_dia \
  --gpu 0

echo "===== DCMamba AMOS test done: $(date) ====="
