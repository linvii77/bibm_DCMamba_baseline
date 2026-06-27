# DCMamba Baseline Reproduction

> Diversity-enhanced Collaborative Mamba for Semi-supervised Medical Image Segmentation  
> Reproduced for BIBM submission. Training on ECCV-format data splits.

---

## Table of Contents
1. [Environment Setup](#environment-setup)
2. [Data Preparation](#data-preparation)
3. [Data Splits](#data-splits)
4. [Training](#training)
5. [Testing & Evaluation](#testing--evaluation)
6. [Results](#results)
7. [Checkpoints](#checkpoints)
8. [Key Code Modifications](#key-code-modifications)

---

## Environment Setup

### Local GPU (CUDA 12.6 + PyTorch 2.3)

```bash
conda create -n dcmamba python=3.12
conda activate dcmamba
pip install torch==2.3.0+cu121 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install timm einops medpy h5py nibabel tqdm scipy surface-distance

# Build mamba_ssm (must use CUDA 12.6 to match PyTorch cu121)
export CUDA_HOME=/usr/local/cuda-12.6
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
cd mamba/ && pip install -e . --no-build-isolation && cd ..
```

### XJTLU HPC (A800, CUDA 11.8)

```bash
# Uses prebuilt mamba_ssm wheel for cu118
conda activate dcmamba_eccv
# See slurm/hpc_env.sh for full environment setup
```

---

## Data Preparation

### Synapse (ECCV format)
- Data root: `~/Desktop/ECCV/Synapse/`
- Format: `.h5` files per volume, keys `image` and `label`
- Intensity: clipped to [-75, 275], normalized to [0, 1]
- Classes: 14 (1 background + 13 foreground organs)

```
ECCV/Synapse/
├── 0001.h5
├── 0002.h5
└── ...
```

Set environment variable:
```bash
export ECCV_ROOT=~/Desktop/ECCV
```

### AMOS (ECCV format)
- Data root: `~/AD_project/AMOS_data/npy/` (on HPC)
- Format: `amos_XXXX_image.npy` + `amos_XXXX_label.npy` per volume, shape `(H, W, D)`
- Intensity: clipped to [-75, 275], normalized to [0, 1]
- Classes: 16 (1 background + 15 foreground organs)

```
npy/
├── amos_0001_image.npy
├── amos_0001_label.npy
└── ...
```

---

## Data Splits

### Synapse 20% Labeled

| Split | Volumes / Slices | Case IDs |
|-------|-----------------|----------|
| **Labeled** | 4 volumes → 866 slices | case0007, case0009, case0021, case0028 |
| **Unlabeled** | 16 volumes | case0002,0003,0005,0006,0022,0024,0025,0027,0031,0033,0034,0035,0037,0038,0039,0040 |
| **Test** | 6 volumes | case0001, case0004, case0023, case0026, case0032, case0036 |

Split files: `splits/synapse/labeled_20p.txt`, `unlabeled_20p.txt`, `test_cases.txt`

> Note: `labeled_20p.txt` contains slice-level entries (e.g. `case0007_slice000`).  
> `unlabeled_20p.txt` contains volume-level entries (e.g. `case0002`).

### AMOS 5% Labeled

| Split | Volumes | Notes |
|-------|---------|-------|
| **Labeled** | 10 volumes | amos_0078,0158,0170,0192,0391,0396,0410,0514,0548,0578 |
| **Unlabeled** | 206 volumes | See `splits/amos/unlabeled_5p.txt` |
| **Test** | 120 volumes | See `splits/amos/test.txt` |

Split files: `splits/amos/labeled_5p.txt`, `unlabeled_5p.txt`, `test.txt`

---

## Training

### Local — Synapse 20%

```bash
export CUDA_HOME=/usr/local/cuda-12.6
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$(python3 -c "import torch; print(torch.__file__.replace('__init__.py','lib'))"):${LD_LIBRARY_PATH:-}
export ECCV_ROOT=~/Desktop/ECCV

python train_dcmamba.py \
  --dataset eccv_synapse \
  --root_path ${ECCV_ROOT}/Synapse \
  --split_dir ${ECCV_ROOT}/synapse_splits \
  --split_labeled labeled_20p \
  --split_unlabeled unlabeled_20p \
  --num_classes 14 \
  --exp dcmamba_eccv_20p \
  --max_iterations 20000 \
  --batch_size 24 \
  --labeled_bs 12 \
  --gpu 0 \
  --seed 1337
```

Total time: ~7h on RTX 3090 / 24GB

### HPC — AMOS 5%

```bash
cd ~/DCMamba-eccv
sbatch slurm/dcmamba_amos_5p_zimu.slurm
```

Key args in slurm script:
```
--dataset eccv_amos
--split_labeled labeled_5p
--split_unlabeled unlabeled_5p
--num_classes 16
--max_iterations 20000
--batch_size 24
--labeled_bs 12
--seed 1337
```

Total time: ~5h45min on A800 80GB

---

## Testing & Evaluation

### Synapse 20%

```bash
export ECCV_ROOT=~/Desktop/ECCV
python test.py \
  --dataset eccv_synapse \
  --exp dcmamba_eccv_20p \
  --num_classes 14 \
  --iteration 20000 \
  --network mambaunet_dia \
  --gpu 0
```

### AMOS 5% (on HPC)

```bash
cd ~/DCMamba-eccv
sbatch slurm/dcmamba_amos_test.slurm
```

### AMOS NSD (post-hoc, from saved predictions)

```bash
# Install surface_distance first
pip install surface-distance

python utils/compute_nsd_amos.py
```

Predictions are saved to `../model_eccv_amos/prediction/dcmamba_amos_5p_post/`.  
NSD is computed from saved `.nii.gz` prediction files + original label `.npy` files without re-running inference.

---

## Results

### Synapse 20% — DCMamba (model1/mambaunet_dia, iter 20000)

| Class | DSC | HD95 (mm) | Jaccard | ASD (mm) | NSD |
|-------|-----|-----------|---------|----------|-----|
| c1  | 0.8004 | 47.71 | 0.6914 | 11.84 | 0.7222 |
| c2  | 0.7822 | 30.93 | 0.6566 |  6.93 | 0.7721 |
| c3  | 0.8148 | 11.35 | 0.7014 |  4.18 | 0.7983 |
| c4  | 0.0763 | 14.91 | 0.0474 |  5.81 | 0.1763 |
| c5  | 0.3811 |  9.53 | 0.2413 |  1.52 | 0.6453 |
| c6  | 0.9191 |  9.39 | 0.8508 |  2.87 | 0.8191 |
| c7  | 0.5639 | 22.72 | 0.4132 |  5.74 | 0.4645 |
| c8  | 0.7572 |  9.92 | 0.6206 |  1.93 | 0.8089 |
| c9  | 0.5074 | 15.65 | 0.3497 |  4.39 | 0.5719 |
| c10 | 0.1910 | 39.38 | 0.1108 |  3.77 | 0.3347 |
| c11 | 0.1628 | 18.62 | 0.0938 |  6.89 | 0.2767 |
| c12 | 0.0000 |  0.00 | 0.0000 |  0.00 | 0.0000 |
| c13 | 0.0000 |  0.00 | 0.0000 |  0.00 | 0.0000 |
| **Avg (13类)** | **0.4582** | **17.70** | **0.3675** | **4.30** | **0.4915** |
| **Avg (11有效类)** | **0.5415** | **20.92** | **0.4528** | **5.08** | **0.5827** |

> c12/c13 在测试集中无对应标注，DSC=0 属正常。

---

### AMOS 5% — DCMamba (model1/mambaunet_dia, iter 20000)

| Class | DSC | HD95 (mm) | Jaccard | ASD (mm) | NSD |
|-------|-----|-----------|---------|----------|-----|
| c1  | 0.7515 | 29.21 | 0.6340 |  9.88 | 0.6977 |
| c2  | 0.6921 | 45.98 | 0.5643 | 15.25 | 0.6526 |
| c3  | 0.6806 | 35.29 | 0.5485 | 11.20 | 0.6653 |
| c4  | 0.4365 | 32.04 | 0.3257 | 14.08 | 0.4820 |
| c5  | 0.3492 | 11.04 | 0.2287 |  3.65 | 0.6007 |
| c6  | 0.8466 | 19.67 | 0.7494 |  5.85 | 0.7259 |
| c7  | 0.5068 | 24.44 | 0.3714 |  6.60 | 0.4635 |
| c8  | 0.7080 | 11.43 | 0.5665 |  3.03 | 0.7486 |
| c9  | 0.4712 | 14.75 | 0.3242 |  4.92 | 0.5456 |
| c10 | 0.3978 | 16.58 | 0.2669 |  5.14 | 0.4934 |
| c11 | 0.2409 | 13.03 | 0.1503 |  6.19 | 0.5224 |
| c12 | 0.1426 | 14.53 | 0.0843 |  7.96 | 0.3618 |
| c13 | 0.2887 | 19.22 | 0.1791 |  6.83 | 0.4313 |
| c14 | 0.5191 | 27.23 | 0.4208 |  9.34 | 0.5284 |
| c15 | 0.3044 | 15.64 | 0.2267 |  6.22 | 0.3575 |
| **Avg** | **0.4891** | **22.01** | **0.3761** | **7.74** | **0.5518** |

---

### Summary

| Experiment | DSC | HD95 (mm) | Jaccard | ASD (mm) | NSD |
|------------|-----|-----------|---------|----------|-----|
| Synapse 20% (13类avg) | 0.4582 | 17.70 | 0.3675 | 4.30 | 0.4915 |
| Synapse 20% (11有效类avg) | 0.5415 | 20.92 | 0.4528 | 5.08 | 0.5827 |
| AMOS 5% (15类avg) | 0.4891 | 22.01 | 0.3761 | 7.74 | 0.5518 |

---

## Checkpoints

### Local (Synapse 20%)

```
~/Desktop/model_eccv_synapse/dcmamba_eccv_20p/
├── model1_iter_10000.pth   # mambaunet_dia  (74MB, mid-training)
├── model1_iter_20000.pth   # mambaunet_dia  (74MB, final ✓ used for eval)
├── model2_iter_10000.pth   # mambaunet      (74MB, mid-training)
└── model2_iter_20000.pth   # mambaunet      (74MB, final)
```

**Best model**: `model1_iter_20000.pth` (mambaunet_dia)

### HPC (AMOS 5%)

```
/gpfs/work/aac/zimuzhang2302/model_eccv_amos/dcmamba_amos_5p/
├── model1_iter_10000.pth   # mambaunet_dia  (74MB, mid-training)
├── model1_iter_20000.pth   # mambaunet_dia  (74MB, final ✓ used for eval)
├── model2_iter_10000.pth   # mambaunet      (74MB, mid-training)
└── model2_iter_20000.pth   # mambaunet      (74MB, final)
```

**Best model**: `model1_iter_20000.pth` (mambaunet_dia)

Pretrained backbone: `pre_trained_weights/vmamba_tiny_e292.pth`

---

## Key Code Modifications

The following files were added or modified from the original DCMamba codebase to support ECCV data format:

| File | Change |
|------|--------|
| `dataloaders/eccv_io.py` | **New**: ECCV Synapse (h5) + AMOS (npy) I/O, intensity normalization, split file reader |
| `dataloaders/eccv_dataset.py` | **New**: `ECCVSynapseSSL`, `ECCVAmosSSL` dataset classes with labeled+unlabeled SSL sampling |
| `utils/val_eccv.py` | **Modified**: 5-metric evaluation (DSC, HD95, Jaccard, ASD, NSD), added `test_all_case_eccv_amos` |
| `utils/compute_nsd_amos.py` | **New**: Post-hoc NSD from saved prediction `.nii.gz` files (no re-inference) |
| `train_dcmamba.py` | **Modified**: Added `eccv_synapse` / `eccv_amos` dataset branches, patch_size=224, mix_size fix |
| `test.py` | **Modified**: Added `eccv_amos` branch, fixed model loading (model1↔mambaunet_dia), 5-metric output |
| `run_local.sh` | **New**: Local training script with CUDA 12.6 environment exports |
| `slurm/dcmamba_amos_5p_zimu.slurm` | **New**: HPC SLURM training job for AMOS 5% |
| `slurm/dcmamba_amos_test.slurm` | **New**: HPC SLURM test job for AMOS |

### Critical Bug Fixes

1. **`mix_size` for AMOS**: Must use `[28, 56, 112, 224]` (not `[32, 64, 128, 256]`) — 128 doesn't divide 224 evenly and causes reshape crash.
2. **CUDA toolkit mismatch (local)**: PyTorch 2.3+cu121 requires CUDA 12.x for `mamba_ssm` compilation. Use `CUDA_HOME=/usr/local/cuda-12.6`.
3. **Model loading in test.py**: Original code always loaded `model2`. Added network-aware loading: `mambaunet_dia` → `model1_iter_X.pth`, `mambaunet` → `model2_iter_X.pth`.
4. **HPC slurm log paths**: Must use `/gpfs/work/` not `/gpfs/home/` — they are different filesystems on XJTLU HPC.
