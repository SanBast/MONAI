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


"""First version of nnQC's mask damage, replaced by corruptions.py (corrupt_ohe_masks_v2)."""


import torch
import torch
import numpy as np
from scipy import ndimage
from scipy.ndimage import binary_erosion, generate_binary_structure, distance_transform_edt, map_coordinates
import random


def radial_pinch(mask, pinch_strength=0.5, center=None):
    """
    Apply radial pinch effect that squeezes the mask toward its center.
    """
    if not mask.any():
        return mask
    
    h, w = mask.shape
    if center is None:
        center = (h // 2, w // 2)
    
    y, x = np.ogrid[:h, :w]
    cy, cx = center
    
    r = np.sqrt((x - cx)**2 + (y - cy)**2)
    max_r = np.sqrt(cx**2 + cy**2)
    
    if max_r > 0:
        r_normalized = r / max_r
        pinch_factor = 1 - pinch_strength * r_normalized
        pinch_factor = np.maximum(pinch_factor, 0.1)
        
        new_x = cx + (x - cx) * pinch_factor
        new_y = cy + (y - cy) * pinch_factor
        
        coords = np.array([new_y.ravel(), new_x.ravel()])
        pinched = map_coordinates(mask.astype(float), coords, order=1, mode='constant', cval=0)
        return (pinched.reshape(mask.shape) > 0.5).astype(mask.dtype)
    
    return mask


def center_of_mass_pinch(mask, pinch_strength=0.3):
    """
    Pinch toward center of mass of the segmentation.
    """
    if not mask.any():
        return mask
    
    binary_mask = mask > 0
    from scipy.ndimage import center_of_mass
    com = center_of_mass(binary_mask)
    
    if np.isnan(com).any():
        return mask
    
    return radial_pinch(mask, pinch_strength, center=(int(com[0]), int(com[1])))


def distance_based_shrink(mask, shrink_factor=0.8):
    """
    Shrink based on distance transform - removes pixels at the boundary.
    """
    if not mask.any():
        return mask
    
    binary_mask = mask > 0
    dist = distance_transform_edt(binary_mask)
    
    threshold = np.percentile(dist[dist > 0], (1 - shrink_factor) * 100)
    shrunk_binary = dist >= threshold
    
    result = np.zeros_like(mask)
    result[shrunk_binary] = mask[shrunk_binary]
    return result


def apply_progressive_pinch(mask, slice_idx, total_slices, 
                           pinch_type='radial',
                           max_pinch_strength=0.7,
                           start_fraction=0.5):
    """
    Apply progressive pinching that increases toward the end slices.
    """
    start_slice = int(total_slices * start_fraction)
    
    if slice_idx < start_slice:
        return mask
    
    normalized_pos = (slice_idx - start_slice) / (total_slices - start_slice - 1) if total_slices > start_slice + 1 else 1
    current_strength = normalized_pos * max_pinch_strength
    
    if pinch_type == 'radial':
        return radial_pinch(mask, current_strength)
    elif pinch_type == 'center_of_mass':
        return center_of_mass_pinch(mask, current_strength)
    elif pinch_type == 'distance':
        shrink_factor = 1.0 - current_strength
        return distance_based_shrink(mask, shrink_factor)
    else:
        return mask


    

def apply_progressive_shrinking(mask, slice_idx, total_slices, 
                               max_iterations=3, 
                               erosion_type='linear',
                               structure_type='cross',
                               start_fraction=0.5):
        """
        Apply progressive erosion to the entire mask (all non-zero values together).
        This preserves class boundaries while shrinking the overall segmentation.
        
        Args:
            mask: Multi-class mask (numpy array) with values 0, 1, 2, etc.
            slice_idx: Current slice index (0-based)
            total_slices: Total number of slices
            max_iterations: Maximum number of erosion iterations
            erosion_type: 'linear', 'quadratic', or 'exponential'
            structure_type: 'cross', 'square', or 'circle'
            start_fraction: Fraction of slices where erosion starts
        
        Returns:
            Shrunken mask with preserved class boundaries
        """
        # Calculate when to start erosion
        start_slice = int(total_slices * start_fraction)
        
        if slice_idx < start_slice:
            return mask  # No erosion for early slices
        
        # Calculate erosion strength based on slice position and type
        normalized_pos = (slice_idx - start_slice) / (total_slices - start_slice - 1) if total_slices > start_slice + 1 else 1
        
        if erosion_type == 'linear':
            erosion_factor = normalized_pos
        elif erosion_type == 'quadratic':
            erosion_factor = normalized_pos ** 2
        elif erosion_type == 'exponential':
            erosion_factor = (np.exp(normalized_pos * 2) - 1) / (np.exp(2) - 1)
        else:
            erosion_factor = normalized_pos
        
        erosion_iterations = int(erosion_factor * max_iterations)
        
        if erosion_iterations == 0:
            return mask
        
        # Define structuring element
        if structure_type == 'cross':
            structure = np.array([[0, 1, 0],
                                [1, 1, 1],
                                [0, 1, 0]], dtype=bool)
        elif structure_type == 'square':
            structure = np.ones((3, 3), dtype=bool)
        elif structure_type == 'circle':
            structure = generate_binary_structure(2, 1)
        else:
            structure = np.array([[0, 1, 0],
                                [1, 1, 1],
                                [0, 1, 0]], dtype=bool)
        
        # Create binary mask of ALL non-zero regions (classes 1, 2, etc.)
        binary_mask = mask > 0
        
        if not binary_mask.any():
            return mask  # No segmentation to erode
        
        # Apply erosion to the binary mask
        eroded_binary = binary_mask.copy()
        for _ in range(erosion_iterations):
            eroded_binary = binary_erosion(eroded_binary, structure=structure)
        
        # Apply the eroded binary mask to preserve only regions that survive erosion
        # This keeps the original class values but only where the eroded mask is True
        result_mask = np.zeros_like(mask)
        result_mask[eroded_binary] = mask[eroded_binary]
        
        return result_mask


###############

def corrupt_ohe_masks(ohe_masks, 
                      corruption_prob=0.7,
                      fp_prob=0.3,
                      hole_prob=0.3, 
                      dilation_prob=0.2,
                      erosion_prob=0.2,
                      max_operations=2):
    """
    Apply random corruptions to one-hot encoded masks
    
    Args:
        ohe_masks: torch.Tensor of shape [B, C, H, W] where C is number of classes
        corruption_prob: Probability that a mask gets corrupted
        fp_prob: Probability of false positive augmentation
        hole_prob: Probability of hole augmentation  
        dilation_prob: Probability of dilation
        erosion_prob: Probability of erosion
        max_operations: Maximum number of operations to apply per mask
        
    Returns:
        torch.Tensor: Corrupted masks of same shape
    """
    device = ohe_masks.device
    dtype = ohe_masks.dtype
    batch_size, num_classes, height, width = ohe_masks.shape
    
    corrupted_masks = ohe_masks.clone()
    
    for b in range(batch_size):
        # Decide if this mask should be corrupted
        if random.random() > corruption_prob:
            continue
            
        # Decide which operations to apply
        operations = []
        if random.random() < fp_prob:
            operations.append('false_positive')
        if random.random() < hole_prob:
            operations.append('holes')
        if random.random() < erosion_prob:
            operations.append('erosion')
        if random.random() < dilation_prob:
            operations.append('dilation')
        
        # Limit number of operations
        if len(operations) > max_operations:
            operations = random.sample(operations, max_operations)
        
        # Apply selected operations
        current_mask = corrupted_masks[b].cpu().numpy()
        
        for operation in operations:
            if operation == 'false_positive':
                current_mask = _apply_false_positives(current_mask)
            elif operation == 'holes':
                current_mask = _apply_holes(current_mask)
            elif operation == 'dilation':
                current_mask = _apply_dilation(current_mask)
            elif operation == 'erosion':
                current_mask = _apply_erosion(current_mask)
        
        corrupted_masks[b] = torch.from_numpy(current_mask).to(device).to(dtype)
    
    return corrupted_masks


def _apply_false_positives(mask):
    """
    Add false positives by mirroring and copying random portions
    Args:
        mask: numpy array of shape [C, H, W]
    Returns:
        numpy array with false positives added
    """
    num_classes, height, width = mask.shape
    
    # Skip background channel (index 0), work on foreground channels
    for c in range(0, num_classes):
        if not np.any(mask[c] > 0.5):
            continue  # Skip if channel is empty
            
        # Find existing regions in this channel
        existing_regions = mask[c] > 0.5
        
        if not np.any(existing_regions):
            continue
        
        # Get bounding box of existing regions
        coords = np.where(existing_regions)
        if len(coords[0]) == 0:
            continue
            
        y_min, y_max = coords[0].min(), coords[0].max()
        x_min, x_max = coords[1].min(), coords[1].max()
        
        # Extract a random portion of the existing region
        region_height = y_max - y_min + 1
        region_width = x_max - x_min + 1
        
        # Random crop size (20-80% of original region)
        crop_ratio = random.uniform(0.2, 0.8)
        crop_h = max(1, int(region_height * crop_ratio))
        crop_w = max(1, int(region_width * crop_ratio))
        
        # Random crop position within the region
        crop_y = random.randint(y_min, max(y_min, y_max - crop_h + 1))
        crop_x = random.randint(x_min, max(x_min, x_max - crop_w + 1))
        
        # Extract the crop
        crop = mask[c, crop_y:crop_y+crop_h, crop_x:crop_x+crop_w]
        
        # Find a new location to place the false positive
        # Try to place it away from existing regions
        distance_map = ndimage.distance_transform_edt(~existing_regions)
        
        # Find suitable locations (far enough from existing regions)
        suitable_locations = distance_map > 5  # At least 5 pixels away
        
        if np.any(suitable_locations):
            # Get possible top-left corners for placement
            possible_y, possible_x = np.where(suitable_locations)
            
            # Filter positions where the crop would fit
            valid_positions = []
            for i in range(len(possible_y)):
                y, x = possible_y[i], possible_x[i]
                if (y + crop_h <= height) and (x + crop_w <= width):
                    valid_positions.append((y, x))
            
            if valid_positions:
                # Randomly choose a position
                new_y, new_x = random.choice(valid_positions)
                
                # Apply mirroring (flip horizontally or vertically randomly)
                if random.random() < 0.5:
                    crop = np.fliplr(crop)
                if random.random() < 0.5:
                    crop = np.flipud(crop)
                
                # Place the false positive
                mask[c, new_y:new_y+crop_h, new_x:new_x+crop_w] = np.maximum(
                    mask[c, new_y:new_y+crop_h, new_x:new_x+crop_w],
                    crop
                )
    
    return mask


def _apply_holes(mask):
    """
    Create holes in existing regions
    Args:
        mask: numpy array of shape [C, H, W]
    Returns:
        numpy array with holes added
    """
    num_classes, height, width = mask.shape
    
    for c in range(0, num_classes):  # Skip background
        if not np.any(mask[c] > 0.5):
            continue
            
        existing_regions = mask[c] > 0.5
        
        # Find connected components
        labeled, num_features = ndimage.label(existing_regions)
        
        for region_id in range(1, num_features + 1):
            region_mask = (labeled == region_id)
            region_size = np.sum(region_mask)
            
            # Only create holes in reasonably sized regions
            if region_size < 100:  # Too small for holes
                continue
                
            # Number of holes to create (1-3)
            num_holes = random.randint(1, 3)
            
            for _ in range(num_holes):
                # Find region coordinates
                coords = np.where(region_mask)
                if len(coords[0]) == 0:
                    continue
                
                # Random center for hole
                idx = random.randint(0, len(coords[0]) - 1)
                center_y, center_x = coords[0][idx], coords[1][idx]
                
                # Random hole size (5-15% of region size)
                hole_size = random.randint(
                    max(2, int(np.sqrt(region_size) * 0.1)),
                    max(3, int(np.sqrt(region_size) * 0.3))
                )
                
                # Create circular hole
                y, x = np.ogrid[:height, :width]
                hole_mask = (y - center_y)**2 + (x - center_x)**2 <= hole_size**2
                
                # Apply hole only within the current region
                hole_mask = hole_mask & region_mask
                mask[c][hole_mask] = 0.0
    
    return mask


def _apply_dilation(mask):
    """
    Apply dilation to regions
    Args:
        mask: numpy array of shape [C, H, W]
    Returns:
        numpy array with dilated regions
    """
    num_classes, height, width = mask.shape
    
    for c in range(0, num_classes):  # Skip background
        if not np.any(mask[c] > 0.5):
            continue
            
        # Random dilation iterations (1-3)
        iterations = random.randint(1, 3)
        
        # Apply dilation
        dilated = ndimage.binary_dilation(
            mask[c] > 0.5, 
            iterations=iterations
        ).astype(np.float32)
        
        mask[c] = dilated
    
    return mask


def _apply_erosion(mask):
    """
    Apply erosion to regions
    Args:
        mask: numpy array of shape [C, H, W]
    Returns:
        numpy array with eroded regions
    """
    num_classes, height, width = mask.shape
    
    for c in range(0, num_classes):  # Skip background
        if not np.any(mask[c] > 0.5):
            continue
            
        # Random erosion iterations (1-2, less aggressive than dilation)
        iterations = random.randint(2, 4)
        
        # Apply erosion
        eroded = ndimage.binary_erosion(
            mask[c] > 0.5, 
            iterations=iterations
        ).astype(np.float32)
        
        mask[c] = eroded
    
    return mask


# Utility function for visualization
def visualize_corruption_comparison(original, corrupted, save_path=None):
    """
    Visualize original vs corrupted masks side by side
    """
    import matplotlib.pyplot as plt
    
    # Convert to class indices for visualization
    orig_classes = torch.argmax(original, dim=1)[0].cpu().numpy()
    corr_classes = torch.argmax(corrupted, dim=1)[0].cpu().numpy()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.imshow(orig_classes, cmap='tab10')
    ax1.set_title('Original')
    ax1.axis('off')
    
    ax2.imshow(corr_classes, cmap='tab10')
    ax2.set_title('Corrupted')
    ax2.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
