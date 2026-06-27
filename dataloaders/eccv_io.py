"""Read-only I/O for ECCV Synapse and AMOS data."""
import os
import re

import h5py
import numpy as np

ECCV_ROOT = os.environ.get(
    'ECCV_ROOT',
    os.path.expanduser('~/Desktop/ECCV'),
)


def read_split_lines(split_name, task='synapse', split_dir=None):
    if split_dir is None:
        split_dir = os.path.join(ECCV_ROOT, 'synapse_splits' if task == 'synapse' else 'amos_splits')

    split_path = os.path.join(split_dir, f'{split_name}.txt')
    if not os.path.isfile(split_path):
        raise FileNotFoundError(split_path)

    entries = []
    with open(split_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            entries.append(line)
    return entries


def parse_synapse_entry(name):
    match = re.search(r'(?:case)?(\d{4})', name)
    if match is None:
        raise ValueError(f'Cannot parse Synapse case id from {name!r}')
    case_id = match.group(1)
    slice_match = re.search(r'_slice(\d+)', name)
    slice_idx = int(slice_match.group(1)) if slice_match else None
    return case_id, slice_idx


def _normalize_volume_axes(arr):
    if arr.ndim != 3:
        raise ValueError(f'Expected 3D volume, got shape {arr.shape}')
    if arr.shape[0] == arr.shape[1]:
        return arr
    d_axis = int(np.argmin(arr.shape))
    if d_axis == 0:
        return np.transpose(arr, (1, 2, 0))
    if d_axis == 1:
        return np.transpose(arr, (0, 2, 1))
    return arr


def _normalize_intensity(image):
    image = image.clip(min=-75, max=275)
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    return image.astype(np.float32)


def read_synapse_volume(case_id, data_dir=None):
    if data_dir is None:
        data_dir = os.path.join(ECCV_ROOT, 'Synapse')
    path = os.path.join(data_dir, f'{case_id}.h5')
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    with h5py.File(path, 'r') as f:
        image = _normalize_volume_axes(f['image'][:])
        label = _normalize_volume_axes(f['label'][:])

    image = _normalize_intensity(image)
    label = label.astype(np.int64)
    return image, label


def read_synapse_slice(case_id, slice_idx, data_dir=None):
    image, label = read_synapse_volume(case_id, data_dir=data_dir)
    depth = image.shape[2]
    if slice_idx < 0 or slice_idx >= depth:
        raise IndexError(f'Slice {slice_idx} out of range for case {case_id} (depth={depth})')
    return image[:, :, slice_idx], label[:, :, slice_idx]


def volume_depth(case_id, data_dir=None):
    if data_dir is None:
        data_dir = os.path.join(ECCV_ROOT, 'Synapse')
    path = os.path.join(data_dir, f'{case_id}.h5')
    with h5py.File(path, 'r') as f:
        vol = _normalize_volume_axes(f['image'][:])
    return vol.shape[2]


# ---------------------------------------------------------------------------
# AMOS helpers
# ---------------------------------------------------------------------------

def parse_amos_entry(name):
    """Return (case_id, slice_idx) from e.g. 'amos_0078' or 'amos_0078_slice042'."""
    match = re.search(r'(amos_\d+)', name)
    if match is None:
        raise ValueError(f'Cannot parse AMOS case id from {name!r}')
    case_id = match.group(1)
    slice_match = re.search(r'_slice(\d+)', name)
    slice_idx = int(slice_match.group(1)) if slice_match else None
    return case_id, slice_idx


def _normalize_amos_intensity(image):
    image = image.clip(min=-75, max=275)
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    return image.astype(np.float32)


def read_amos_volume(case_id, data_dir=None):
    if data_dir is None:
        data_dir = os.path.join(ECCV_ROOT, 'AMOS')
    img_path = os.path.join(data_dir, f'{case_id}_image.npy')
    lbl_path = os.path.join(data_dir, f'{case_id}_label.npy')
    if not os.path.isfile(img_path):
        raise FileNotFoundError(img_path)
    image = np.load(img_path)   # (H, W, D)
    label = np.load(lbl_path)
    image = _normalize_amos_intensity(image)
    label = label.astype(np.int64)
    return image, label


def read_amos_slice(case_id, slice_idx, data_dir=None):
    image, label = read_amos_volume(case_id, data_dir=data_dir)
    depth = image.shape[2]
    if slice_idx < 0 or slice_idx >= depth:
        raise IndexError(f'Slice {slice_idx} out of range for AMOS case {case_id} (depth={depth})')
    return image[:, :, slice_idx], label[:, :, slice_idx]


def amos_volume_depth(case_id, data_dir=None):
    if data_dir is None:
        data_dir = os.path.join(ECCV_ROOT, 'AMOS')
    img_path = os.path.join(data_dir, f'{case_id}_image.npy')
    img = np.load(img_path, mmap_mode='r')
    return img.shape[2]
