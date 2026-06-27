import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom
from tqdm import tqdm

from dataloaders.eccv_io import parse_synapse_entry, read_synapse_volume, parse_amos_entry, read_amos_volume


def calculate_metric_percase(pred, gt, spacing_mm=(1.0, 1.0, 1.0)):
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        jc = metric.binary.jc(pred, gt)
        asd = metric.binary.asd(pred, gt)
        try:
            from surface_distance import compute_surface_distances, compute_surface_dice_at_tolerance
            surf = compute_surface_distances(gt.astype(bool), pred.astype(bool), spacing_mm)
            nsd = compute_surface_dice_at_tolerance(surf, tolerance_mm=2.0)
        except Exception:
            nsd = 0.0
        return dice, hd95, jc, asd, nsd
    return 0.0, 0.0, 0.0, 0.0, 0.0


def test_synapse_volume(image, label, model, classes, patch_size=(224, 224)):
    """Slice-wise 2D inference on a volume [D, H, W]."""
    if torch.is_tensor(image):
        image = image.cpu().numpy()
    if torch.is_tensor(label):
        label = label.cpu().numpy()
    while image.ndim > 3:
        image = image[0]
    while label.ndim > 3:
        label = label[0]

    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice_img = image[ind]
        x, y = slice_img.shape
        resized = zoom(slice_img, (patch_size[0] / x, patch_size[1] / y), order=3)
        input_tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float().cuda()
        model.eval()
        with torch.no_grad():
            output = model(input_tensor)
            if isinstance(output, (tuple, list)):
                output = output[0]
            out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
            out = out.cpu().numpy()
            prediction[ind] = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)

    metric_list = []
    for cls in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == cls, label == cls))
    return metric_list


def validate_synapse_volumes(valloader, model, num_classes, patch_size):
    model.eval()
    metric_list = 0.0
    count = 0
    for sampled_batch in valloader:
        metric_i = test_synapse_volume(
            sampled_batch['image'],
            sampled_batch['label'],
            model,
            classes=num_classes,
            patch_size=patch_size,
        )
        metric_list += np.array(metric_i)
        count += 1
    if count == 0:
        return 0.0, 0.0
    metric_list = metric_list / count
    mean_dice = float(np.mean(metric_list[:, 0]))
    mean_hd95 = float(np.mean(metric_list[:, 1]))
    return mean_dice, mean_hd95


def test_all_case_eccv(net, case_entries, data_dir, num_classes, patch_size, save_result=True, test_save_path=None):
    import nibabel as nib

    total_metric = []
    for entry in tqdm(case_entries):
        case_id, _ = parse_synapse_entry(entry)
        image, label = read_synapse_volume(case_id, data_dir=data_dir)
        image = np.transpose(image, (2, 0, 1))
        label = np.transpose(label, (2, 0, 1))

        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice_img = image[ind]
            x, y = slice_img.shape
            resized = zoom(slice_img, (patch_size[0] / x, patch_size[1] / y), order=3)
            input_tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float().cuda()
            with torch.no_grad():
                output = net(input_tensor)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
                out = out.cpu().numpy()
                prediction[ind] = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)

        single_metric = np.zeros((5, num_classes - 1))
        for c in range(1, num_classes):
            single_metric[:, c - 1] = calculate_metric_percase(prediction == c, label == c)
        print(case_id, 'DSC:', single_metric[0])
        total_metric.append(np.expand_dims(single_metric, axis=0))

        if save_result and test_save_path is not None:
            nib.save(nib.Nifti1Image(prediction.astype(np.float32), np.eye(4)), test_save_path + case_id + '_pred.nii.gz')
            nib.save(nib.Nifti1Image(image.astype(np.float32), np.eye(4)), test_save_path + case_id + '_img.nii.gz')
            nib.save(nib.Nifti1Image(label.astype(np.float32), np.eye(4)), test_save_path + case_id + '_gt.nii.gz')

    total_array = np.concatenate(total_metric, axis=0)
    avg_metric, std = np.mean(total_array, axis=0), np.std(total_array, axis=0)
    print('average metric is {}'.format(avg_metric))
    print('average std is {}'.format(std))
    return avg_metric, std


def test_all_case_eccv_amos(net, case_ids, data_dir, num_classes, patch_size, save_result=True, test_save_path=None):
    import nibabel as nib

    total_metric = []
    for case_id in tqdm(case_ids):
        image, label = read_amos_volume(case_id, data_dir=data_dir)
        image = np.transpose(image, (2, 0, 1))
        label = np.transpose(label, (2, 0, 1))

        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice_img = image[ind]
            x, y = slice_img.shape
            resized = zoom(slice_img, (patch_size[0] / x, patch_size[1] / y), order=3)
            input_tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float().cuda()
            with torch.no_grad():
                output = net(input_tensor)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
                out = out.cpu().numpy()
                prediction[ind] = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)

        single_metric = np.zeros((5, num_classes - 1))
        for c in range(1, num_classes):
            single_metric[:, c - 1] = calculate_metric_percase(prediction == c, label == c)
        print(case_id, 'DSC:', single_metric[0])
        total_metric.append(np.expand_dims(single_metric, axis=0))

        if save_result and test_save_path is not None:
            nib.save(nib.Nifti1Image(prediction.astype(np.float32), np.eye(4)),
                     test_save_path + case_id + '_pred.nii.gz')

    total_array = np.concatenate(total_metric, axis=0)
    avg_metric, std = np.mean(total_array, axis=0), np.std(total_array, axis=0)
    print('average metric is {}'.format(avg_metric))
    print('average std is {}'.format(std))
    return avg_metric, std
