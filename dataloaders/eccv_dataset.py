import random

import numpy as np
import torch
from torch.utils.data import Dataset

from dataloaders.eccv_io import (
    parse_synapse_entry,
    read_synapse_slice,
    read_synapse_volume,
    read_split_lines,
    volume_depth,
    parse_amos_entry,
    read_amos_slice,
    read_amos_volume,
    amos_volume_depth,
)


class ECCVSynapseLabeledDataset(Dataset):
    """Slice-level labeled samples from split files such as labeled_20p.txt."""

    def __init__(self, split, transform=None, strong_transform=None, data_dir=None, split_dir=None):
        self.entries = read_split_lines(split, task='synapse', split_dir=split_dir)
        self.transform = transform
        self.strong_transform = strong_transform
        self.data_dir = data_dir
        print(f'[eccv_synapse/labeled/{split}] {len(self.entries)} slices')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        case_id, slice_idx = parse_synapse_entry(entry)
        image, label = read_synapse_slice(case_id, slice_idx, data_dir=self.data_dir)
        sample = {'image': image, 'label': label}
        return self._finalize_sample(sample, entry)

    def _finalize_sample(self, sample, name):
        if self.transform:
            sample = self.transform(sample)
        if self.strong_transform:
            raw_img = torch.from_numpy(sample['image'].astype(np.float32)).unsqueeze(0)
            sample_strong = self.strong_transform({
                'image': sample['image'],
                'label': sample['label'],
            })
            sample['strong_aug'] = sample_strong['image']
            sample['image'] = raw_img
            sample['label'] = torch.from_numpy(sample['label']).long()
        sample['name'] = name
        return sample


class ECCVSynapseUnlabeledDataset(Dataset):
    """Volume-level unlabeled samples; random slice per access."""

    def __init__(self, split, transform=None, strong_transform=None, data_dir=None, split_dir=None):
        self.entries = read_split_lines(split, task='synapse', split_dir=split_dir)
        self.transform = transform
        self.strong_transform = strong_transform
        self.data_dir = data_dir
        self.depths = {}
        for entry in self.entries:
            case_id, slice_idx = parse_synapse_entry(entry)
            if slice_idx is not None:
                raise ValueError(
                    f'Unlabeled split expects volume ids, got slice entry {entry!r}'
                )
            self.depths[case_id] = volume_depth(case_id, data_dir=self.data_dir)
        print(f'[eccv_synapse/unlabeled/{split}] {len(self.entries)} volumes')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        case_id, _ = parse_synapse_entry(entry)
        slice_idx = random.randint(0, self.depths[case_id] - 1)
        image, label = read_synapse_slice(case_id, slice_idx, data_dir=self.data_dir)
        name = f'{entry}_slice{slice_idx:03d}'
        sample = {'image': image, 'label': label}
        return self._finalize_sample(sample, name)

    def _finalize_sample(self, sample, name):
        if self.transform:
            sample = self.transform(sample)
        if self.strong_transform:
            raw_img = torch.from_numpy(sample['image'].astype(np.float32)).unsqueeze(0)
            sample_strong = self.strong_transform({
                'image': sample['image'],
                'label': sample['label'],
            })
            sample['strong_aug'] = sample_strong['image']
            sample['image'] = raw_img
            sample['label'] = torch.from_numpy(sample['label']).long()
        sample['name'] = name
        return sample


class ECCVSynapseVolumeDataset(Dataset):
    """Volume-level dataset for validation / testing."""

    def __init__(self, split, data_dir=None, split_dir=None):
        self.entries = read_split_lines(split, task='synapse', split_dir=split_dir)
        self.data_dir = data_dir
        print(f'[eccv_synapse/volumes/{split}] {len(self.entries)} volumes')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        case_id, slice_idx = parse_synapse_entry(entry)
        if slice_idx is not None:
            raise ValueError(f'Expected volume id, got {entry!r}')
        image, label = read_synapse_volume(case_id, data_dir=self.data_dir)
        image = np.transpose(image, (2, 0, 1))
        label = np.transpose(label, (2, 0, 1))
        return {
            'image': torch.from_numpy(image.astype(np.float32)).unsqueeze(0),
            'label': torch.from_numpy(label.astype(np.uint8)),
            'case_id': case_id,
        }


class ECCVSynapseSSL(Dataset):
    def __init__(self, labeled_split, unlabeled_split, transform=None, strong_transform=None,
                 data_dir=None, split_dir=None):
        self.labeled = ECCVSynapseLabeledDataset(
            labeled_split,
            transform=transform,
            strong_transform=strong_transform,
            data_dir=data_dir,
            split_dir=split_dir,
        )
        self.unlabeled = ECCVSynapseUnlabeledDataset(
            unlabeled_split,
            transform=transform,
            strong_transform=strong_transform,
            data_dir=data_dir,
            split_dir=split_dir,
        )

    def __len__(self):
        return len(self.labeled) + len(self.unlabeled)

    def __getitem__(self, idx):
        if idx < len(self.labeled):
            return self.labeled[idx]
        return self.unlabeled[idx - len(self.labeled)]

    @property
    def labeled_len(self):
        return len(self.labeled)

    @property
    def unlabeled_len(self):
        return len(self.unlabeled)


# ---------------------------------------------------------------------------
# AMOS datasets
# ---------------------------------------------------------------------------

class ECCVAmosLabeledDataset(Dataset):
    """Expands volume-level labeled_Np.txt into per-slice samples."""

    def __init__(self, split, transform=None, strong_transform=None, data_dir=None, split_dir=None):
        volume_ids = read_split_lines(split, task='amos', split_dir=split_dir)
        self.data_dir = data_dir
        self.transform = transform
        self.strong_transform = strong_transform
        self.entries = []
        for vid in volume_ids:
            case_id, _ = parse_amos_entry(vid)
            depth = amos_volume_depth(case_id, data_dir=self.data_dir)
            for s in range(depth):
                self.entries.append((case_id, s))
        print(f'[eccv_amos/labeled/{split}] {len(volume_ids)} volumes → {len(self.entries)} slices')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        case_id, slice_idx = self.entries[idx]
        image, label = read_amos_slice(case_id, slice_idx, data_dir=self.data_dir)
        name = f'{case_id}_slice{slice_idx:03d}'
        sample = {'image': image, 'label': label}
        return self._finalize(sample, name)

    def _finalize(self, sample, name):
        if self.transform:
            sample = self.transform(sample)
        if self.strong_transform:
            sample_strong = self.strong_transform({'image': sample['image'], 'label': sample['label']})
            sample['strong_aug'] = sample_strong['image']
            sample['image'] = torch.from_numpy(sample['image'].astype(np.float32)).unsqueeze(0)
            sample['label'] = torch.from_numpy(sample['label']).long()
        sample['name'] = name
        return sample


class ECCVAmosUnlabeledDataset(Dataset):
    """Volume-level unlabeled samples; random slice per access."""

    def __init__(self, split, transform=None, strong_transform=None, data_dir=None, split_dir=None):
        volume_ids = read_split_lines(split, task='amos', split_dir=split_dir)
        self.data_dir = data_dir
        self.transform = transform
        self.strong_transform = strong_transform
        self.entries = []
        self.depths = {}
        for vid in volume_ids:
            case_id, _ = parse_amos_entry(vid)
            self.entries.append(case_id)
            self.depths[case_id] = amos_volume_depth(case_id, data_dir=self.data_dir)
        print(f'[eccv_amos/unlabeled/{split}] {len(self.entries)} volumes')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        case_id = self.entries[idx]
        slice_idx = random.randint(0, self.depths[case_id] - 1)
        image, label = read_amos_slice(case_id, slice_idx, data_dir=self.data_dir)
        name = f'{case_id}_slice{slice_idx:03d}'
        sample = {'image': image, 'label': label}
        return self._finalize(sample, name)

    def _finalize(self, sample, name):
        if self.transform:
            sample = self.transform(sample)
        if self.strong_transform:
            sample_strong = self.strong_transform({'image': sample['image'], 'label': sample['label']})
            sample['strong_aug'] = sample_strong['image']
            sample['image'] = torch.from_numpy(sample['image'].astype(np.float32)).unsqueeze(0)
            sample['label'] = torch.from_numpy(sample['label']).long()
        sample['name'] = name
        return sample


class ECCVAmosSSL(Dataset):
    def __init__(self, labeled_split, unlabeled_split, transform=None, strong_transform=None,
                 data_dir=None, split_dir=None):
        self.labeled = ECCVAmosLabeledDataset(
            labeled_split, transform=transform, strong_transform=strong_transform,
            data_dir=data_dir, split_dir=split_dir,
        )
        self.unlabeled = ECCVAmosUnlabeledDataset(
            unlabeled_split, transform=transform, strong_transform=strong_transform,
            data_dir=data_dir, split_dir=split_dir,
        )

    def __len__(self):
        return len(self.labeled) + len(self.unlabeled)

    def __getitem__(self, idx):
        if idx < len(self.labeled):
            return self.labeled[idx]
        return self.unlabeled[idx - len(self.labeled)]

    @property
    def labeled_len(self):
        return len(self.labeled)

    @property
    def unlabeled_len(self):
        return len(self.unlabeled)
