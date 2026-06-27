"""Compute NSD for saved AMOS predictions (no re-inference needed)."""
import os
import glob
import numpy as np
import nibabel as nib
from tqdm import tqdm
from surface_distance import compute_surface_distances, compute_surface_dice_at_tolerance

PRED_DIR = '/gpfs/work/aac/zimuzhang2302/model_eccv_amos/prediction/dcmamba_amos_5p_post'
LABEL_DIR = '/gpfs/work/aac/zimuzhang2302/AD_project/AMOS_data/npy'
NUM_CLASSES = 16
TOLERANCE_MM = 2.0
SPACING = (1.0, 1.0, 1.0)

pred_files = sorted(glob.glob(os.path.join(PRED_DIR, '*_pred.nii.gz')))
print(f'Found {len(pred_files)} prediction files')

all_nsd = []
for pred_path in tqdm(pred_files):
    case_id = os.path.basename(pred_path).replace('_pred.nii.gz', '')
    label_path = os.path.join(LABEL_DIR, f'{case_id}_label.npy')

    pred = np.round(nib.load(pred_path).get_fdata()).astype(np.int32)
    label = np.load(label_path).astype(np.int32)

    # align axes: label is (H,W,D), pred was saved as (D,H,W) → transpose pred
    if pred.shape != label.shape:
        pred = np.transpose(pred, (1, 2, 0))

    nsd_per_class = []
    for c in range(1, NUM_CLASSES):
        p = (pred == c).astype(bool)
        g = (label == c).astype(bool)
        if p.sum() > 0 and g.sum() > 0:
            surf = compute_surface_distances(g, p, SPACING)
            nsd_val = compute_surface_dice_at_tolerance(surf, TOLERANCE_MM)
        else:
            nsd_val = 0.0
        nsd_per_class.append(nsd_val)

    print(f'{case_id} NSD: {[round(v,4) for v in nsd_per_class]}')
    all_nsd.append(nsd_per_class)

all_nsd = np.array(all_nsd)
avg_nsd = np.mean(all_nsd, axis=0)
print(f'\nNSD per class: {[round(v,4) for v in avg_nsd.tolist()]}')
print(f'Avg NSD: {np.mean(avg_nsd):.4f}')
