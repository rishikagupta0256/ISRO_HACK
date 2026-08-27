import numpy as np
import torch
from torch.utils.data import Dataset

def extract_patches(ir_image, rgb_image, patch_size=256, stride=64):
    """
    Slides a window across the full scene, cutting it into many smaller
    paired IR/RGB patches. 'stride' smaller than 'patch_size' means patches
    overlap — this artificially increases how many training examples we get
    from a single scene, which matters a lot since we only have one scene.
    """
    ir_patches, rgb_patches = [], []
    h, w = ir_image.shape
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            ir_patches.append(ir_image[y:y+patch_size, x:x+patch_size])
            rgb_patches.append(rgb_image[y:y+patch_size, x:x+patch_size, :])
    return ir_patches, rgb_patches
def train_val_split(ir_patches, rgb_patches, val_fraction=0.15, seed=42):
    """
    Splits patches into training and validation sets. We use a fixed random
    seed so the split is reproducible every run — important for fair comparison
    across experiments. Validation patches are NEVER shown to the model during
    training; they exist purely to check if the model generalizes.
    """
    import random
    random.seed(seed)
    indices = list(range(len(ir_patches)))
    random.shuffle(indices)

    val_count = max(1, int(len(indices) * val_fraction))
    val_idx = set(indices[:val_count])

    train_ir, train_rgb, val_ir, val_rgb = [], [], [], []
    for i, (ir, rgb) in enumerate(zip(ir_patches, rgb_patches)):
        if i in val_idx:
            val_ir.append(ir); val_rgb.append(rgb)
        else:
            train_ir.append(ir); train_rgb.append(rgb)
    return train_ir, train_rgb, val_ir, val_rgb

class IRColorizationDataset(Dataset):
    """Wraps our patch lists into a PyTorch Dataset, which is the standard
    interface PyTorch's training loop expects for feeding data in batches."""
    def __init__(self, ir_patches, rgb_patches):
        self.ir_patches = ir_patches
        self.rgb_patches = rgb_patches

    def __len__(self):
        return len(self.ir_patches)

    def __getitem__(self, idx):
        # Rescale from our 0-1 preprocessing convention to [-1, 1],
        # matching the Tanh activation at the Generator's output.
        ir = self.ir_patches[idx] * 2 - 1
        rgb = self.rgb_patches[idx] * 2 - 1

        ir_tensor = torch.from_numpy(ir).float().unsqueeze(0)       # shape (1, H, W)
        rgb_tensor = torch.from_numpy(rgb).float().permute(2, 0, 1)  # shape (3, H, W)
        return ir_tensor, rgb_tensor