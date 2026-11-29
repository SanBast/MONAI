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


"""nnQC's own MONAI-style transforms (organ cropping along the slice axis, slice position, ...)."""


import torch
import torch
import numpy as np
from monai.transforms import MapTransform, Transform
from monai.config import KeysCollection
from typing import Dict, Hashable, Mapping, Optional


def compute_slice_ratio_from_volume(volume):
    if volume.ndim > 3:
        volume = volume.squeeze(0)  # Remove channel
    if volume.ndim != 3:
        raise ValueError("Input tensor must be 3-dimensional")
    
    total_slices = volume.shape[-1]
    denom = max(total_slices - 1, 1)

    # normalized slice position in [0, 1] (0 = first slice, 1 = last slice).
    # Uses the slice index over total slices - not the foreground-slice count -
    # so the ratio is a clean, monotonic position signal even at apex/base.
    slice_ratios = torch.zeros(volume.shape, device=volume.device)
    for i in range(total_slices):
        slice_ratios[..., i] = i / denom
    return slice_ratios[None]


class CropAroundNonZerod_Advanced(Transform):
    """
    Advanced version with additional options for non-zero detection and cropping.
    
    Args:
        keys: Keys of the corresponding items to be transformed.
        reference_key: Key of the tensor used to determine non-zero regions.
        axis: The axis along which to find non-zero values and crop.
        margin: Additional margin to add around the non-zero region.
        threshold: Threshold for considering values as "non-zero" (default: 0).
        min_crop_size: Minimum size of the cropped region.
        allow_missing_keys: Don't raise exception if key is missing.
    """
    
    def __init__(
        self,
        keys: KeysCollection,
        reference_key: str,
        axis: int = -1,
        margin: int = 0,
        threshold: float = 0,
        min_crop_size: Optional[int] = None,
        allow_missing_keys: bool = False,
    ):
        super().__init__()
        self.keys = keys
        self.reference_key = reference_key
        self.axis = axis
        self.margin = margin
        self.threshold = threshold
        self.min_crop_size = min_crop_size
        self.allow_missing_keys = allow_missing_keys
    
    def _find_nonzero_bounds(self, tensor: torch.Tensor, axis: int) -> tuple[int, int]:
        """Find bounds of values above threshold along the specified axis."""
        actual_axis = axis if axis >= 0 else tensor.ndim + axis
        
        if actual_axis >= tensor.ndim or actual_axis < 0:
            raise ValueError(f"Axis {axis} is out of bounds for tensor with {tensor.ndim} dimensions")
        
        axes_to_sum = list(range(tensor.ndim))
        axes_to_sum.remove(actual_axis)
        
        if len(axes_to_sum) > 0:
            projection = torch.sum(torch.abs(tensor), dim=axes_to_sum)
        else:
            projection = torch.abs(tensor)
        
        above_threshold = projection > self.threshold
        nonzero_indices = torch.nonzero(above_threshold, as_tuple=True)[0]
        
        if len(nonzero_indices) == 0:
            return 0, tensor.shape[actual_axis]
        
        start_idx = nonzero_indices[0].item()
        end_idx = nonzero_indices[-1].item() + 1
        
        return start_idx, end_idx
    
    def __call__(self, data: Mapping[Hashable, torch.Tensor]) -> Dict[Hashable, torch.Tensor]:
        d = dict(data)
        
        if self.reference_key not in d:
            raise KeyError(f"Reference key '{self.reference_key}' not found in data")
        
        reference_tensor = d[self.reference_key]
        start_idx, end_idx = self._find_nonzero_bounds(reference_tensor, self.axis)
        
        actual_axis = self.axis if self.axis >= 0 else reference_tensor.ndim + self.axis
        axis_size = reference_tensor.shape[actual_axis]
        
        start_idx = max(0, start_idx - self.margin)
        end_idx = min(axis_size, end_idx + self.margin)
        
        if self.min_crop_size is not None:
            current_size = end_idx - start_idx
            if current_size < self.min_crop_size:
                additional_needed = self.min_crop_size - current_size
                expand_left = additional_needed // 2
                expand_right = additional_needed - expand_left
                
                start_idx = max(0, start_idx - expand_left)
                end_idx = min(axis_size, end_idx + expand_right)
                
                if end_idx - start_idx < self.min_crop_size:
                    if end_idx == axis_size:
                        start_idx = max(0, axis_size - self.min_crop_size)
                    elif start_idx == 0:
                        end_idx = min(axis_size, self.min_crop_size)
        
        for key in self.keys:
            if key not in d:
                if self.allow_missing_keys:
                    continue
                else:
                    raise KeyError(f"Key '{key}' not found in data")
            
            tensor = d[key]
            tensor_axis = self.axis if self.axis >= 0 else tensor.ndim + self.axis
            
            if tensor_axis >= tensor.ndim or tensor_axis < 0:
                raise ValueError(f"Axis {self.axis} is out of bounds for tensor '{key}'")
            
            if tensor.shape[tensor_axis] != reference_tensor.shape[actual_axis]:
                raise ValueError(f"Shape mismatch along axis {self.axis}")
            
            slices = [slice(None)] * tensor.ndim
            slices[tensor_axis] = slice(start_idx, end_idx)
            d[key] = tensor[tuple(slices)]
        
        return d


class SelectRandomOrganChanneld(MapTransform):
    """
    Takes a multi-channel One-Hot Encoded (OHE) mask [C, H, W, D] and selects
    a single, non-background channel that contains a positive label.
    
    Returns a binary mask [1, H, W, D] for the selected organ.
    
    Args:
        keys: Keys of the OHE mask to transform.
        label_key: The key to store the selected class index (for conditioning).
        allow_background: If True, allows selecting the background 
                          channel (index 0) as a valid "organ".
    """
    def __init__(self, keys: KeysCollection, label_key: str = "label_class_index", allow_background: bool = False) -> None:
        super().__init__(keys)
        self.allow_background = allow_background
        self.label_key = label_key

    def __call__(self, data: Mapping[Hashable, torch.Tensor]) -> Dict[Hashable, torch.Tensor]:
        d = dict(data)
        for key in self.keys:
            ohe_mask = d[key] # Shape [C, H, W, D]
            
            # Determine which channels are present
            channel_sums = torch.sum(ohe_mask, dim=(1, 2, 3))
            
            if self.allow_background:
                present_channels = torch.where(channel_sums > 0)[0]
            else:
                # Only consider foreground (organ) channels [1:]
                present_channels = torch.where(channel_sums[1:] > 0)[0] + 1
            
            if len(present_channels) > 0:
                # Randomly select one
                selected_channel_idx = present_channels[
                    torch.randint(len(present_channels), (1,))
                ].item()
            else:
                # Fall back to background if no foreground organs are present
                selected_channel_idx = 0

            # Get the selected channel and add a channel dim
            # [C, H, W, D] -> [H, W, D] -> [1, H, W, D]
            d[key] = ohe_mask[selected_channel_idx].unsqueeze(0) 
            
            # Store the selected index for conditioning
            d[self.label_key] = torch.tensor(selected_channel_idx, dtype=torch.long)
            
        return d


class LoadNumpyd(MapTransform):
    """
    Dictionary-based transform to load a NumPy array from a file.
    """
    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False
    ):
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data: Mapping[Hashable, any]) -> Dict[Hashable, any]:
        d = dict(data)
        for key in self.keys:
            if key not in d:
                if self.allow_missing_keys:
                    continue
                else:
                    raise KeyError(f"Key '{key}' not found in data.")

            file_path = d[key]
            if file_path is None:
                 raise FileNotFoundError(f"File path for key '{key}' was None.")

            try:
                np_data = np.load(file_path)
                d[key] = torch.from_numpy(np_data).float()
            except Exception as e:
                raise IOError(f"Could not load numpy file {file_path} for key '{key}'.") from e
        
        return d


class MapLabelsToTextd(MapTransform):
    """
    Dictionary-based transform to map a class index to a text string.
    """
    def __init__(
        self,
        keys: KeysCollection,
        label_map: Dict[int, str],
        allow_missing_keys: bool = False
    ):
        super().__init__(keys, allow_missing_keys)
        # Convert string keys from JSON to int
        self.label_map = {int(k): v for k, v in label_map.items()}

    def __call__(self, data: Mapping[Hashable, any]) -> Dict[Hashable, any]:
        d = dict(data)
        for key in self.keys:
            class_index = d[key].item() # Expects a 0-dim tensor
            if class_index not in self.label_map:
                # Fallback to background if class index is not in map
                print(f"Warning: Class index {class_index} not found in label_map. Defaulting to 'background'.")
                class_index = 0
                
            d[key + "_text"] = self.label_map[class_index]
        return d
