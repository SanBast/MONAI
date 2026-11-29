# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from monai.apps.nnqc.transforms import (
    CropAroundNonZerod_Advanced,
    LoadNumpyd,
    MapLabelsToTextd,
    SelectRandomOrganChanneld,
    compute_slice_ratio_from_volume,
)



"""Data loading for nnQC: dataset pairing, spacing and the 2-D/3-D dataloaders."""

import os
import re
import fnmatch  
import glob

import torch
import torch
import numpy as np
from monai.apps import DecathlonDataset
from monai.data import DataLoader, CacheDataset, list_data_collate
from monai.transforms import (
    CenterSpatialCropd,
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    Lambdad,
    LoadImaged,
    Orientationd,
    RandSpatialCropSamplesd,
    ScaleIntensityRangePercentilesd,
    ScaleIntensityRanged,
    NormalizeIntensityd,
    SplitDimd,
    SqueezeDimd,
    AsDiscreted,
    CropForegroundd,
    Resized,
    CopyItemsd,
    RandSpatialCropd,
    Spacingd,
    RandCoarseDropoutd,
)
from monai import transforms
from monai.utils import progress_bar
from typing import Dict, Tuple, Optional, List


#function that given a root directory, image pattern and label pattern, returns the median spacing of training images
def compute_spacing(root_dir, args, save=False):
    """
    Compute the median spacing of images in the dataset.
    Args:
        root_dir: Root directory of the dataset
        save: Whether to save the computed spacing to a file
    Returns:
        Median spacing as a tuple of floats
    """
    
    #check if spacing.txt already exists
    spacing_file = os.path.join(root_dir, "spacing.txt")
    if os.path.exists(spacing_file):
        print(f"Spacing file already exists: {spacing_file}")
        with open(spacing_file, "r") as f:
            spacing = f.read().strip().split()
            spacing = tuple(float(s) for s in spacing)
        print(f"Loaded spacing: {spacing}")
        return spacing
    
    paired_files = find_paired_files(
        root_dir=root_dir,
        image_pattern=args.image_pattern,
        label_pattern=args.label_pattern,
        recursive=True,
        case_sensitive=False
    )
    
    if not paired_files:
        raise ValueError(f"No paired files found in root dir: {root_dir} with patterns: "
                         f"images='{args.image_pattern}', labels='{args.label_pattern}'")
    print(f"Found {len(paired_files)} paired files")
    spacings = []
    for i, pair in enumerate(paired_files):
        #open with nibabel
        image_path = pair['label']
        import nibabel as nib
        img = nib.load(image_path)
        # orient image to RAS
        img = nib.as_closest_canonical(img)
        # get spacing
        spacing = img.header.get_zooms()[:3]
        if len(spacing) < 3:
            raise ValueError(f"Image {image_path} does not have 3D spacing information.")
        progress_bar(i + 1, len(paired_files), f"Spacing for {pair['label']}: {spacing}")
        spacings.append(spacing)
        
    median_spacing = np.median(spacings, axis=0)
    median_spacing = tuple(median_spacing)
    print(f"Computed median spacing: {median_spacing}\n")
    if save:
        with open(os.path.join(root_dir, "spacing.txt"), "w") as f:
            f.write(f"{median_spacing[0]} {median_spacing[1]} {median_spacing[2]}\n")
    return median_spacing


def create_transforms(args, channel=0, sample_axis=0):
    """
    Create the same transforms used during validation.
    
    Args:
        args: Configuration arguments
        channel: Channel to select for image
        sample_axis: Axis for sampling
    
    Returns:
        MONAI Compose transform
    """
    
    # Calculate size divisible and patch size
    size_divisible_3d = 2 ** (len(args.autoencoder_def["channels"]) + len(args.diffusion_def["channels"]) - 2)
    train_patch_size = args.autoencoder_train["patch_size"][:2]  # Take first 2 dimensions
    
    # Determine intensity scaling based on modality
    # Out-of-window clipping (opt-in via env/config `clip_intensity`).
    # Historically the CT window [-57, 164] HU was scaled WITHOUT clip, so air
    # (-1000) and bone (+1000) span ~[-4.3, +4.3] and the organ occupies ~12% of
    # the intensity range - notably squashing the contrast that the frozen CLIP
    # tower sees after its per-slice min-max. Kept off by default because the
    # shipped checkpoints were trained on unclipped inputs; enable it for NEW
    # training runs (it is part of the input distribution, i.e. a new regime).
    _clip = bool(getattr(args, "clip_intensity", False))
    if hasattr(args, 'modality') and args.modality == 'mri':
        intensity_transform = ScaleIntensityRangePercentilesd(
            keys="image", lower=0, upper=99.5, b_min=0, b_max=1, clip=_clip
        )
    elif hasattr(args, 'modality') and args.modality == 'ct':
        intensity_transform = ScaleIntensityRanged(
            keys="image", a_min=-57, a_max=164, b_min=0, b_max=1, clip=_clip
        )
    elif hasattr(args, 'modality') and args.modality == 'us':
        intensity_transform = NormalizeIntensityd(
            keys="image", nonzero=True, channel_wise=True
        )
    
    # Determine compute dtype
    compute_dtype = torch.float32
    
    val_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Lambdad(keys="image", func=lambda x: x[channel, :, :, :]),
        Lambdad(keys="label", func=lambda x: torch.where(x[0] > .5, 1, 0)) if args.num_classes == 1 else Lambdad(keys="label", func=lambda x: x[0]),
        EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel"),
        EnsureTyped(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        CropAroundNonZerod_Advanced(keys=["image", "label"], reference_key="label", axis=3),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        #DivisiblePadd(keys=["image", "label"], k=size_divisible_3d),
        #Resized(keys=["image", "label"], spatial_size=(train_patch_size[0], train_patch_size[1], -1), mode=("area", "nearest")),
        intensity_transform,
        CopyItemsd(keys=["label"], times=1, names=["slice_label"]),
        Lambdad(keys=["slice_label"], func=lambda x: compute_slice_ratio_from_volume(x)[0, 0, 0]),
        Lambdad(keys=["image", "label"], func=lambda x: x.permute(3, 0, 1, 2)),
        EnsureTyped(keys=["image", "label", "slice_label"], dtype=compute_dtype),
    ])
    
    return val_transforms


# --- File Finding Utilities ---

def extract_identifier(filename: str, pattern: str) -> str:
    """Extract identifier from filename based on pattern."""
    identifier = filename
    
    # Remove common extensions
    for ext in ['.nii.gz', '.nii', '.dcm', '.png', '.jpg', '.tiff']:
        if identifier.lower().endswith(ext):
            identifier = identifier[:-len(ext)]
            break
    
    # Remove pattern-specific parts
    pattern_parts = pattern.replace('*', '').replace('?', '').split('.')
    for part in pattern_parts:
        if part and part in identifier:
            identifier = identifier.replace(part, '')
    
    # Clean up common separators
    return identifier.strip('_-.')


# Minimum `calculate_match_score` needed to accept an image/label pair. An exact
# identifier match scores 10 (equality) + 5 (subset) + 2 per shared token, so 10
# accepts exact matches and rejects pairs that only share a token or two.
MIN_PAIR_SCORE = 10.0


def calculate_match_score(img_id: str, lbl_id: str, img_name: str, lbl_name: str) -> float:
    """Calculate how well two files match based on identifiers and names."""
    score = 0.0
    
    if img_id == lbl_id:
        score += 10.0  # Perfect ID match
    
    if img_id in lbl_id or lbl_id in img_id:
        score += 5.0  # Good subset match
    
    # Score based on common parts (e.g., 'train_1234' vs 'train_1234_0000')
    common_parts = set(img_id.split('_')) & set(lbl_id.split('_'))
    score += len(common_parts) * 2.0
    
    # Bonus for being in the same parent directory
    img_parts = img_name.split(os.sep)
    lbl_parts = lbl_name.split(os.sep)
    if len(img_parts) > 1 and len(lbl_parts) > 1:
        if img_parts[-2] == lbl_parts[-2]:
            score += 3.0
    return score


def find_paired_files(
    root_dir: str,
    image_pattern: str,
    label_pattern: str,
    recursive: bool = True,
    case_sensitive: bool = False
) -> List[Dict[str, str]]:
    """
    Find paired image and label files based on patterns.
    
    Args:
        root_dir: Root directory to search
        image_pattern: Glob pattern for image files
        label_pattern: Glob pattern for label files
        recursive: Whether to search recursively
        case_sensitive: Whether pattern matching is case sensitive
        
    Returns:
        List of dictionaries with 'image' and 'label' file paths
    """
    
    image_regex = re.compile(fnmatch.translate(image_pattern))
    label_regex = re.compile(fnmatch.translate(label_pattern))
    
    if not case_sensitive:
        # Re-compile regex with IGNORECASE flag
        image_regex = re.compile(fnmatch.translate(image_pattern), re.IGNORECASE)
        label_regex = re.compile(fnmatch.translate(label_pattern), re.IGNORECASE)
    
    search_pattern = "**/*" if recursive else "*"
    all_files = glob.glob(os.path.join(root_dir, search_pattern), recursive=recursive)
    
    image_files = []
    label_files = []
    
    print(f"Scanning {len(all_files)} files...")
    for file_path in all_files:
        if not os.path.isfile(file_path):
            continue
            
        filename = os.path.basename(file_path)
        
        # Use re.match with fnmatch.translate, which is a robust
        # way to match glob patterns against filenames.
        # The 'elif' is critical to prevent greedy matching.
        if image_regex.match(filename):
            image_files.append(file_path)
        elif label_regex.match(filename):
            label_files.append(file_path)
    
    print(f"Found {len(image_files)} images and {len(label_files)} labels.")

    # --- CORRECT PAIRING LOGIC ---
    # This replaces the buggy list comprehension
    paired_files = []
    unmatched = []
    for img_path in sorted(image_files):
        img_name = os.path.basename(img_path)
        img_identifier = extract_identifier(img_name, image_pattern)
        
        best_match = None
        best_score = -1
        
        for lbl_path in sorted(label_files):
            lbl_name = os.path.basename(lbl_path)
            lbl_identifier = extract_identifier(lbl_name, label_pattern)
            
            score = calculate_match_score(img_identifier, lbl_identifier, img_name, lbl_name)
            
            if score > best_score:
                best_score = score
                best_match = lbl_path
        
        # Require a real identifier match, not merely "the best of a bad lot".
        # `best_match` is always truthy when any label exists, so without this
        # threshold an unrelated label is silently accepted as the pair and the
        # model trains on mismatched image/label data.
        if best_match is not None and best_score >= MIN_PAIR_SCORE:
            paired_files.append({
                'image': img_path,
                'label': best_match
            })
        else:
            unmatched.append(os.path.basename(img_path))

    if unmatched:
        preview = ", ".join(unmatched[:5]) + (" ..." if len(unmatched) > 5 else "")
        print(f"WARNING: {len(unmatched)} image(s) had no confident label match "
              f"(score < {MIN_PAIR_SCORE}) and were dropped: {preview}")

    print(f"Successfully created {len(paired_files)} pairs.")
    return paired_files


def prepare_general_dataloader(
    args: str,
    image_pattern: str,
    label_pattern: str,
    batch_size: int = 1,
    patch_size: Tuple[int, int, int] = (64, 64, 64),
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    sample_axis: int = 2,
    world_size: int = 1,
    cache: float = 0.0,
    randcrop: bool = False,
    size_divisible=4,
    num_center_slice=80,
    amp: bool = False,
    train_split: float = 0.8,
    validation_split: float = 0.2,
    test_split: float = 0.0,
    random_seed: int = 42,
    recursive: bool = True,
    case_sensitive: bool = False,
    **dataloader_kwargs
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    
    # Honour data_base_dir / --data-dir. This used to be the literal "dataset",
    # which silently ignored the configured data root.
    data_root = os.path.join(getattr(args, "data_base_dir", None) or "dataset", args.task)
    print("Searching for paired files in: ", data_root)
    print(f"Image pattern: {image_pattern}")
    print(f"Label pattern: {label_pattern}")

    # Find paired files
    paired_files = find_paired_files(
        root_dir=data_root,
        image_pattern=image_pattern,
        label_pattern=label_pattern,
        recursive=recursive,
        case_sensitive=case_sensitive
    )
    
    if not paired_files:
        raise ValueError(f"No paired files found in given root dir with patterns: "
                        f"images='{image_pattern}', labels='{label_pattern}'")
    
    print(f"Found {len(paired_files)} paired files")
    
    # Validate splits
    assert abs(train_split + validation_split + test_split - 1.0) < 1e-6, \
        "train_split + validation_split + test_split must equal 1.0"
    
    # Split data
    torch.manual_seed(random_seed)
    indices = torch.randperm(len(paired_files)).tolist()
    
    n_train = int(len(paired_files) * train_split)
    n_val = int(len(paired_files) * validation_split)
    n_test = len(paired_files) - n_train - n_val
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:] if n_test > 0 else []
    
    # Create datasets
    train_data = [paired_files[i] for i in train_indices]
    val_data = [paired_files[i] for i in val_indices]
    test_data = [paired_files[i] for i in test_indices] if test_indices else None
    
    print(f"Data split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data) if test_data else 0}")
    
    ddp_bool = world_size > 1
    channel = args.channel  # 0 = Flair, 1 = T1
    assert channel in [0, 1, 2, 3], "Choose a valid channel"

    if sample_axis == 0:
        # sagittal
        train_patch_size = [1] + patch_size
        val_patch_size = [num_center_slice] + patch_size
        size_divisible_3d = [1, size_divisible, size_divisible]
    elif sample_axis == 1:
        # coronal
        train_patch_size = [patch_size[0], 1, patch_size[1]]
        val_patch_size = [patch_size[0], num_center_slice, patch_size[1]]
        size_divisible_3d = [size_divisible, 1, size_divisible]
    elif sample_axis == 2:
        # axial
        train_patch_size = patch_size + [1]
        val_patch_size = patch_size + [num_center_slice]
        size_divisible_3d = [size_divisible, size_divisible, 1]
    else:
        raise ValueError("sample_axis has to be in [0,1,2]")

    if randcrop:
        train_crop_transform = RandSpatialCropSamplesd(
            keys=["image", "label", "slice_label"],
            roi_size=train_patch_size,
            random_center=True,  # sample slices across the whole volume (incl. apex/base);
                                 # random_center=False collapsed every sample to the centre slice
            random_size=False,
            num_samples=batch_size,
        )
    else:
        train_crop_transform = CenterSpatialCropd(keys=["image", "label"], roi_size=val_patch_size)

    if amp:
        compute_dtype = torch.float16
    else:
        compute_dtype = torch.float32

    # Out-of-window clipping (opt-in via env/config `clip_intensity`).
    # Historically the CT window [-57, 164] HU was scaled WITHOUT clip, so air
    # (-1000) and bone (+1000) span ~[-4.3, +4.3] and the organ occupies ~12% of
    # the intensity range - notably squashing the contrast that the frozen CLIP
    # tower sees after its per-slice min-max. Kept off by default because the
    # shipped checkpoints were trained on unclipped inputs; enable it for NEW
    # training runs (it is part of the input distribution, i.e. a new regime).
    _clip = bool(getattr(args, "clip_intensity", False))
    if hasattr(args, 'modality') and args.modality == 'mri':
        intensity_transform = ScaleIntensityRangePercentilesd(
            keys="image", lower=0, upper=99.5, b_min=0, b_max=1, clip=_clip
        )
    elif hasattr(args, 'modality') and args.modality == 'ct':
        intensity_transform = ScaleIntensityRanged(
            keys="image", a_min=-57, a_max=164, b_min=0, b_max=1, clip=_clip
        )
    elif hasattr(args, 'modality') and args.modality == 'us':
        intensity_transform = NormalizeIntensityd(
            keys="image", nonzero=True, channel_wise=True
        )    
    train_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Lambdad(keys="image", func=lambda x: x[channel, :, :, :]),
            Lambdad(keys="label", func=lambda x: torch.where(x[0] > .5, 1, 0)) if args.num_classes == 1 else Lambdad(keys="label", func=lambda x:x[0]),
            EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel"),
            EnsureTyped(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            #Lambdad(keys=['image', 'label'], func=lambda x: print(x.shape)),
            #Spacingd(keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")),
            CropAroundNonZerod_Advanced(keys=["image", "label"], reference_key="label", axis=3),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            Resized(keys=["image", "label"], spatial_size=(train_patch_size[0], train_patch_size[1], -1), mode=("area", "nearest")),
            transforms.CopyItemsd(keys=["label"], times=1, names=["slice_label"]),
            Lambdad(keys=["slice_label"], func=lambda x: compute_slice_ratio_from_volume(x)),
            #DivisiblePadd(keys=["image", "label"], k=size_divisible_3d),
            intensity_transform,
            train_crop_transform,
            SqueezeDimd(keys=["image", "label", "slice_label"], dim=1 + sample_axis),
            Lambdad(keys=["slice_label"], func=lambda x: x[0, 0, 0]),
            EnsureTyped(keys=["image", "label", "slice_label"], dtype=compute_dtype),
            
        ]
    )
    val_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Lambdad(keys="image", func=lambda x: x[channel, :, :, :]),
            #Lambdad(keys='label', func=lambda x: print(x.shape)),
            Lambdad(keys="label", func=lambda x: torch.where(x[0] > .5, 1, 0)) if args.num_classes == 1 else Lambdad(keys="label", func=lambda x:x[0]),
            EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel"),
            EnsureTyped(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            #Spacingd(keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")),
            CropAroundNonZerod_Advanced(keys=["image", "label"], reference_key="label", axis=3),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            #DivisiblePadd(keys=["image", "label"], k=size_divisible_3d),
            Resized(keys=["image", "label"], spatial_size=(train_patch_size[0], train_patch_size[1], batch_size), mode=("area", "nearest")),
            intensity_transform,
            transforms.CopyItemsd(keys=["label"], times=1, names=["slice_label"]),
            Lambdad(keys=["slice_label"], func=lambda x: compute_slice_ratio_from_volume(x)),
            SplitDimd(keys=["image", "label", "slice_label"], dim=1 + sample_axis, keepdim=False, list_output=True),
            Lambdad(keys=["slice_label"], func=lambda x: x[0, 0, 0]),
            EnsureTyped(keys=["image", "label", "slice_label"], dtype=compute_dtype),
        ]
    )
    
    # Create MONAI datasets
    train_ds = CacheDataset(data=train_data, transform=train_transforms, cache_rate=cache, num_workers=8)
    val_ds = CacheDataset(data=val_data, transform=val_transforms, cache_rate=cache, num_workers=8)
    test_ds = CacheDataset(data=test_data, transform=val_transforms, cache_rate=cache, num_workers=8) if test_data else None
    
    # Distributed sampling. Without these the loaders hand every rank the *same*
    # volumes (so 4 GPUs recompute one GPU's work), and the trainer's
    # `loader.sampler.set_epoch(epoch)` call raises AttributeError on the plain
    # SequentialSampler. The MSD loader has always done this; this one did not.
    train_sampler = None
    val_sampler = None
    if ddp_bool:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_ds, num_replicas=world_size, rank=torch.distributed.get_rank(), shuffle=True
        )
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_ds, num_replicas=world_size, rank=torch.distributed.get_rank(), shuffle=False
        )

    # Batch dimension comes from RandSpatialCropSamplesd (num_samples=batch_size)
    # flattened by list_data_collate, so the loader itself walks one volume at a
    # time.
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=(train_sampler is None),
        num_workers=0,
        sampler=train_sampler,
        **dataloader_kwargs
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        sampler=val_sampler,
        **dataloader_kwargs
    )

    test_loader = None
    if test_ds:
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            **dataloader_kwargs
        )
    
    # Print sample paths for verification
    print("\nSample paired files:")
    for i, pair in enumerate(train_data[:3]):
        print(f"  {i+1}. Image: {pair['image']}")
        print(f"     Label: {pair['label']}")
    
    print(f'TRAIN: Image shape {train_ds[0][0]["image"].shape}, Label shape {train_ds[0][0]["label"].shape}')
    print(f'VAL: Image shape {val_ds[0][0]["image"].shape}, Label shape {val_ds[0][0]["label"].shape}\n')

    # Always a 3-tuple. This used to return 2 values when the int-truncated
    # split happened to leave no test remainder, which crashed the diffusion
    # trainer and evaluate() - both of which unpack three.
    return train_loader, val_loader, test_loader


def prepare_general_3d_dataloader(
    args: object,  # Use a simple object or Namespace for args
    image_pattern: str,
    label_pattern: str,
    num_classes_total: int, # Total number of classes for OHE (e.g., 15)
    batch_size: int = 1,
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    spacing: Tuple[float, float, float] = (1.5, 1.5, 1.5),
    world_size: int = 1,
    cache_rate: float = 1.0,
    amp: bool = False,
    train_split: float = 0.8,
    validation_split: float = 0.2,
    test_split: float = 0.0,
    random_seed: int = 42,
    recursive: bool = True,
    case_sensitive: bool = False,
    num_workers: int = 4,
    **dataloader_kwargs
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    
    print("Searching for paired files in: ", os.path.join("dataset", args.task))
    print(f"Image pattern: {image_pattern}")
    print(f"Label pattern: {label_pattern}")
    
    # 1. Find paired files (using your existing function)
    paired_files = find_paired_files(
        root_dir=os.path.join("dataset", args.task),
        image_pattern=image_pattern,
        label_pattern=label_pattern,
        recursive=recursive,
        case_sensitive=case_sensitive
    )
    
    if not paired_files:
        raise ValueError(f"No paired files found in given root dir with patterns: "
                        f"images='{image_pattern}', labels='{label_pattern}'")
    
    print(f"Found {len(paired_files)} paired files")    
    # 2. Split data
    assert abs(train_split + validation_split + test_split - 1.0) < 1e-6, \
        "train_split + validation_split + test_split must equal 1.0"
    
    torch.manual_seed(random_seed)
    indices = torch.randperm(len(paired_files)).tolist()
    
    n_train = int(len(paired_files) * train_split)
    n_val = int(len(paired_files) * validation_split)
    n_test = len(paired_files) - n_train - n_val
    
    train_data = [paired_files[i] for i in indices[:n_train]]
    val_data = [paired_files[i] for i in indices[n_train:n_train + n_val]]
    test_data = [paired_files[i] for i in indices[n_train + n_val:]] if n_test > 0 else None
    
    print(f"Data split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data) if test_data else 0}")
    
    # 3. Setup DDP and Dtype
    ddp_bool = world_size > 1
    channel = args.channel  # 0 = Flair, 1 = T1, etc.
    compute_dtype = torch.float16 if amp else torch.float32

    # 4. Define Intensity Transform
    if hasattr(args, 'modality') and args.modality == 'mri':
        intensity_transform = ScaleIntensityRangePercentilesd(
            keys="image", lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
        )
    elif hasattr(args, 'modality') and args.modality == 'ct':
        intensity_transform = ScaleIntensityRanged(
            keys="image", a_min=-1000, a_max=1000, b_min=0.0, b_max=1.0, clip=True # Example CT range
        )
    elif hasattr(args, 'modality') and args.modality == 'us':
        intensity_transform = NormalizeIntensityd(
            keys="image", nonzero=True, channel_wise=True
        )    
    else: # Default to MRI
        intensity_transform = ScaleIntensityRangePercentilesd(
            keys="image", lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
        )
        
    # 5. Define 3D Transforms
    base_transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        # Select image channel (e.g., from multi-modal) and ensure label is Long
        Lambdad(keys="image", func=lambda x: x[channel, :, :, :]),
        EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"), # Add channel back
        Lambdad(keys="label", func=lambda x: x[0].long()), # Select first label channel, make Long
        EnsureChannelFirstd(keys=["label"], channel_dim="no_channel"), # Add channel back
        
        Orientationd(keys=["image", "label"], axcodes="RAS", as_closest_canonical=True),
        Spacingd(
            keys=["image", "label"], 
            pixdim=spacing, 
            mode=("bilinear", "nearest")
        ),
        intensity_transform,
        CropForegroundd(keys=["image", "label"], source_key="image", margin=10),
        Resized(
            keys=["image", "label"], 
            spatial_size=(256, 256, 128), 
            mode=("trilinear", "nearest")
        ),
        AsDiscreted(keys="label", to_onehot=num_classes_total, dim=0),
        SelectRandomOrganChanneld(keys="label", label_key="label_class_index"),
        # Now 'label' is [1, H, W, D] binary mask for one organ
        # and 'label_class_index' holds the class ID (e.g., 3 for Liver)
        EnsureTyped(keys=["image", "label"], dtype=compute_dtype),
    ]
    
    # Define Train and Val transforms
    train_transforms = Compose(
        base_transforms + [
            RandSpatialCropd(
                keys=["image", "label"], 
                roi_size=patch_size, 
                random_size=False
            )
        ]
    )
    
    val_transforms = Compose(
        base_transforms + [
            RandSpatialCropd( # Validate on random patches as well
                keys=["image", "label"], 
                roi_size=patch_size, 
                random_size=False
            )
        ]
    )
    
    # 6. Create Datasets
    train_ds = CacheDataset(
        data=train_data, 
        transform=train_transforms, 
        cache_rate=cache_rate, 
        num_workers=num_workers
    )
    val_ds = CacheDataset(
        data=val_data, 
        transform=val_transforms, 
        cache_rate=cache_rate, 
        num_workers=num_workers
    )
    test_ds = CacheDataset(
        data=test_data, 
        transform=val_transforms, 
        cache_rate=cache_rate, 
        num_workers=num_workers
    ) if test_data else None
    
    # 7. Create Dataloaders
    train_sampler = None
    val_sampler = None
    if ddp_bool:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_ds, num_replicas=world_size, rank=torch.distributed.get_rank()
        )
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_ds, num_replicas=world_size, rank=torch.distributed.get_rank(), shuffle=False
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(not ddp_bool),
        num_workers=num_workers,
        sampler=train_sampler,
        collate_fn=list_data_collate,
        pin_memory=True,
        **dataloader_kwargs
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size, # Use batch_size=1 for validation if preferred
        shuffle=False,
        num_workers=num_workers,
        sampler=val_sampler,
        collate_fn=list_data_collate,
        pin_memory=True,
        **dataloader_kwargs
    )
    
    test_loader = None
    if test_ds:
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size, # Use batch_size=1 for test
            shuffle=False,
            num_workers=num_workers,
            collate_fn=list_data_collate,
            pin_memory=True,
            **dataloader_kwargs
        )
    
    # Print sample paths for verification
    print("\nSample paired files (Train):")
    for i, pair in enumerate(train_data[:3]):
        print(f"  {i+1}. Image: {pair['image']}")
        print(f"     Label: {pair['label']}")
    
    return train_loader, val_loader, test_loader


def prepare_ldm_3d_dataloader(
    args: object,
    paired_files: List[Dict[str, str]],
    feature_dir: str, # Path to the pre-computed MAISI features
    num_classes_total: int,
    label_map: Dict[int, str], # Map from index to text
    batch_size: int = 1,
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    corruption_holes: Tuple[int, int] = (1, 8),
    corruption_spatial_size: Tuple[int, int] = (4, 16),
    world_size: int = 1,
    cache_rate: float = 1.0,
    amp: bool = False,
    train_split: float = 0.8,
    validation_split: float = 0.2,
    test_split: float = 0.0,
    random_seed: int = 42,
    num_workers: int = 8,
    **dataloader_kwargs
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    
    if not paired_files:
        raise ValueError("No paired files provided.")
    
    # --- 1. Create new file list with feature paths ---
    ldm_file_list = []
    dataset_root = os.path.join("dataset", args.task)
    
    for pair in paired_files:
        image_path = pair["image"]
        label_path = pair["label"]
        
        # Get relative path of the image
        # e.g., "subject_001/train_001_0000.nii.gz"
        relative_path = os.path.relpath(image_path, start=dataset_root)
        
        # Change the extension to .npy
        if relative_path.endswith(".nii.gz"):
            feature_rel_path = relative_path[:-7] + ".npy"
        else:
            feature_rel_path = os.path.splitext(relative_path)[0] + ".npy"
            
        feature_path = os.path.join(feature_dir, feature_rel_path)
        
        if os.path.exists(feature_path):
            ldm_file_list.append({
                "label": label_path,
                "maisi_latent": feature_path
                # We don't need the original "image" path anymore
            })
        else:
            print(f"Warning: Skipping {image_path}, corresponding feature not found at {feature_path}")

    print(f"Found {len(ldm_file_list)} complete data triplets (label, feature).")

    # --- 2. Split data ---
    torch.manual_seed(random_seed)
    indices = torch.randperm(len(ldm_file_list)).tolist()
    
    n_train = int(len(ldm_file_list) * train_split)
    n_val = int(len(ldm_file_list) * validation_split)
    n_test = len(ldm_file_list) - n_train - n_val
    
    train_data = [ldm_file_list[i] for i in indices[:n_train]]
    val_data = [ldm_file_list[i] for i in indices[n_train:n_train + n_val]]
    test_data = [ldm_file_list[i] for i in indices[n_train + n_val:]] if n_test > 0 else None
    
    print(f"LDM Data split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data) if test_data else 0}")
    
    ddp_bool = world_size > 1
    compute_dtype = torch.float16 if amp else torch.float32
        
    # --- 3. Define 3D Transforms ---
    
    # Keys for synchronous cropping
    crop_keys = ["label", "corrupted_label"]
    
    base_transforms = [
        # Load all 2 data types
        LoadImaged(keys=["label"]),
        LoadNumpyd(keys=["maisi_latent"]), # Loads .npy file
        
        EnsureChannelFirstd(keys=["label"]),
        
        # --- Prepare Label (for AE) ---
        Lambdad(keys="label", func=lambda x: x[0].long()),
        EnsureChannelFirstd(keys=["label"], channel_dim="no_channel"),
        Orientationd(keys=["label"], axcodes="RAS", as_closest_canonical=True),
        AsDiscreted(keys="label", to_onehot=num_classes_total),
        SelectRandomOrganChanneld(keys="label", label_key="class_index"),
        MapLabelsToTextd(keys="class_index", label_map=label_map), # Adds "class_index_text"
        
        CopyItemsd(keys="label", times=1, names="corrupted_label"),
        RandCoarseDropoutd(
            keys="corrupted_label",
            holes=corruption_holes[0], # Min holes
            spatial_size=corruption_spatial_size,
            prob=1.0, # Always corrupt
            max_holes=corruption_holes[1], # Max holes
        ),
        
        EnsureTyped(keys=["label", "corrupted_label"], dtype=compute_dtype),
        # maisi_latent is already a float tensor
    ]
    
    # Note: We apply cropping *before* resampling (Spacingd)
    # This is much more efficient.
    
    train_transforms = Compose(
        base_transforms + [
            # 1. Crop Label and Corrupted Label in sync
            RandSpatialCropd(
                keys=crop_keys, 
                roi_size=patch_size, 
                random_size=False
            ),
            # 2. We don't need Spacingd here if the VAE already handled it.
            #    If the VAE was trained on patches *without* spacing,
            #    we should match that.
        ]
    )
    
    val_transforms = Compose(
        base_transforms + [
            # 1. Crop Label and Corrupted Label in sync
            RandSpatialCropd(
                keys=crop_keys, 
                roi_size=patch_size, 
                random_size=False
            )
        ]
    )
    
    # --- 4. Create Datasets ---
    train_ds = CacheDataset(
        data=train_data, 
        transform=train_transforms, 
        cache_rate=cache_rate, 
        num_workers=num_workers
    )
    val_ds = CacheDataset(
        data=val_data, 
        transform=val_transforms, 
        cache_rate=cache_rate, 
        num_workers=num_workers
    )
    
    # ... (rest of dataloader/sampler logic is unchanged) ...
    train_sampler = None
    val_sampler = None
    if ddp_bool:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_ds, num_replicas=world_size, rank=torch.distributed.get_rank()
        )
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_ds, num_replicas=world_size, rank=torch.distributed.get_rank(), shuffle=False
        )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=(not ddp_bool), num_workers=num_workers,
        sampler=train_sampler, collate_fn=list_data_collate, pin_memory=True, **dataloader_kwargs
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        sampler=val_sampler, collate_fn=list_data_collate, pin_memory=True, **dataloader_kwargs
    )
    
    test_loader = None # Not implemented here
    
    return train_loader, val_loader, test_loader


def prepare_msd_dataloader(
    args,
    batch_size,
    patch_size,
    spacing,
    amp=False,
    sample_axis=2,
    randcrop=True,
    rank=0,
    world_size=1,
    cache=0.0,
    download=False,
    size_divisible=4,
    num_center_slice=80,
):
    ddp_bool = world_size > 1
    channel = args.channel  # 0 = Flair, 1 = T1
    assert channel in [0, 1, 2, 3], "Choose a valid channel"

    if sample_axis == 0:
        # sagittal
        train_patch_size = [1] + patch_size
        val_patch_size = [num_center_slice] + patch_size
        size_divisible_3d = [1, size_divisible, size_divisible]
    elif sample_axis == 1:
        # coronal
        train_patch_size = [patch_size[0], 1, patch_size[1]]
        val_patch_size = [patch_size[0], num_center_slice, patch_size[1]]
        size_divisible_3d = [size_divisible, 1, size_divisible]
    elif sample_axis == 2:
        # axial
        train_patch_size = patch_size + [1]
        val_patch_size = patch_size + [num_center_slice]
        size_divisible_3d = [size_divisible, size_divisible, 1]
    else:
        raise ValueError("sample_axis has to be in [0,1,2]")

    if randcrop:
        train_crop_transform = RandSpatialCropSamplesd(
            keys=["image", "label", "slice_label"],
            roi_size=train_patch_size,
            random_center=True,  # sample slices across the whole volume (incl. apex/base);
                                 # random_center=False collapsed every sample to the centre slice
            random_size=False,
            num_samples=batch_size,
        )
    else:
        train_crop_transform = CenterSpatialCropd(keys=["image", "label"], roi_size=val_patch_size)

    if amp:
        compute_dtype = torch.float16
    else:
        compute_dtype = torch.float32

    train_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Lambdad(keys="image", func=lambda x: x[channel, :, :, :]),
            Lambdad(keys="label", func=lambda x: x[0, :, :, :]),
            #Lambdad(keys='label', func=lambda x: print(x.shape)),
            Lambdad(keys="label", func=lambda x: torch.where(x > .5, 1, 0)) if args.num_classes == 1 else Lambdad(keys="label", func=lambda x:x),
            EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel"),
            EnsureTyped(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            #Spacingd(keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")),
            CropAroundNonZerod_Advanced(keys=["image", "label"], reference_key="label", axis=3),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            Resized(keys=["image", "label"], spatial_size=(train_patch_size[0], train_patch_size[1], -1), mode=("area", "nearest")),
            #DivisiblePadd(keys=["image", "label"], k=size_divisible_3d),
            ScaleIntensityRangePercentilesd(
                keys="image", lower=0.05, upper=99.5, b_min=0, b_max=1
                ) if args.modality == 'mri' else ScaleIntensityRanged(
                keys="image", a_min=-57, a_max=164, b_min=0, b_max=1, clip=True
                ),
            transforms.CopyItemsd(keys=["label"], times=1, names=["slice_label"]),
            Lambdad(keys=["slice_label"], func=lambda x: compute_slice_ratio_from_volume(x)),
            train_crop_transform,
            SqueezeDimd(keys=["image", "label", "slice_label"], dim=1 + sample_axis),
            Lambdad(keys=["slice_label"], func=lambda x: x[0, 0, 0]),
            EnsureTyped(keys=["image", "label", "slice_label"], dtype=compute_dtype),
            
        ]
    )
    val_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Lambdad(keys="image", func=lambda x: x[channel, :, :, :]),
            Lambdad(keys="label", func=lambda x: x[0, :, :, :]),
            #Lambdad(keys='label', func=lambda x: print(x.shape)),
            Lambdad(keys="label", func=lambda x: torch.where(x > .5, 1, 0)) if args.num_classes == 1 else Lambdad(keys="label", func=lambda x:x),
            EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel"),
            EnsureTyped(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            #Spacingd(keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")),
            CropAroundNonZerod_Advanced(keys=["image", "label"], reference_key="label", axis=3),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            #DivisiblePadd(keys=["image", "label"], k=size_divisible_3d),
            Resized(keys=["image", "label"], spatial_size=(train_patch_size[0], train_patch_size[1], -1), mode=("area", "nearest")),
            ScaleIntensityRangePercentilesd(
                keys="image", lower=0, upper=99.5, b_min=0, b_max=1
                ) if args.modality == 'mri' else ScaleIntensityRanged(
                keys="image", a_min=-57, a_max=164, b_min=0, b_max=1
                ),
            transforms.CopyItemsd(keys=["label"], times=1, names=["slice_label"]),
            Lambdad(keys=["slice_label"], func=lambda x: compute_slice_ratio_from_volume(x)),
            SplitDimd(keys=["image", "label", "slice_label"], dim=1 + sample_axis, keepdim=False, list_output=True),
            Lambdad(keys=["slice_label"], func=lambda x: x[0, 0, 0]),
            EnsureTyped(keys=["image", "label", "slice_label"], dtype=compute_dtype),
        ]
    )
    
    os.makedirs(args.data_base_dir, exist_ok=True)
    train_ds = DecathlonDataset(
        root_dir=args.data_base_dir,
        task=args.task,  # e.g., "Task01_BrainTumour"
        section="training",  # validation
        cache_rate=cache,  # you may need a few Gb of RAM... Set to 0 otherwise
        num_workers=8,
        download=download,  # Set download to True if the dataset hasnt been downloaded yet
        seed=0,
        transform=train_transforms,
    )
    val_ds = DecathlonDataset(
        root_dir=args.data_base_dir,
        task=args.task,  # e.g., "Task01_BrainTumour"
        section="validation",  # validation
        cache_rate=cache,  # you may need a few Gb of RAM... Set to 0 otherwise
        num_workers=8,
        download=download,  # Set download to True if the dataset hasnt been downloaded yet
        seed=0,
        transform=val_transforms,
    )
    if ddp_bool:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_ds, num_replicas=world_size, rank=rank)
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_ds, num_replicas=world_size, rank=rank)
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        sampler=train_sampler,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        sampler=val_sampler,
    )
    if rank == 0:
        print(f'TRAIN: Image shape {train_ds[0][0]["image"].shape}, Label shape {train_ds[0][0]["label"].shape}')
        print(f'VAL: Image shape {val_ds[0][0]["image"].shape}, Label shape {val_ds[0][0]["label"].shape}\n')
    
    return train_loader, val_loader
