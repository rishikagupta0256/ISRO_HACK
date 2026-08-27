import sys
sys.path.append(".")

import matplotlib.pyplot as plt
from preprocessing.preprocess import load_processed_band, load_rgb_composite
from training.dataset import extract_patches

# Placeholders — replace with YOUR actual file paths and MTL.txt values
IR_PATH = r"data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B5.TIF"

RED_PATH = r"data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B4.TIF"

GREEN_PATH = r"data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B3.TIF"

BLUE_PATH = r"data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B2.TIF"
MULT, ADD = 2.75e-05, -0.2

ir_full = load_processed_band(IR_PATH, MULT, ADD, target_size=(1024, 1024))
scales = {'B2': (MULT, ADD), 'B3': (MULT, ADD), 'B4': (MULT, ADD)}
rgb_full = load_rgb_composite(RED_PATH, GREEN_PATH, BLUE_PATH, scales, target_size=(1024, 1024))

# Try a smaller stride here to preview how much extra data it buys us
ir_patches, rgb_patches = extract_patches(ir_full, rgb_full, patch_size=256, stride=64)

print(f"Total patches extracted: {len(ir_patches)}")
print(f"IR patch shape: {ir_patches[0].shape}")   # expect (256, 256)
print(f"RGB patch shape: {rgb_patches[0].shape}")  # expect (256, 256, 3)

# Sanity check: every IR patch must have a matching RGB patch
assert len(ir_patches) == len(rgb_patches), "Mismatch between IR and RGB patch counts!"

# Visually spot-check a handful of patches — do IR structure and RGB colors
# actually correspond to the SAME location? Misaligned patches would be a bug.
num_preview = 4
fig, axes = plt.subplots(2, num_preview, figsize=(12, 6))
for i in range(num_preview):
    idx = i * (len(ir_patches) // num_preview)  # spread previews across the scene
    axes[0, i].imshow(ir_patches[idx], cmap='gray')
    axes[0, i].set_title(f"IR patch #{idx}")
    axes[1, i].imshow(rgb_patches[idx])
    axes[1, i].set_title(f"RGB patch #{idx}")
plt.tight_layout()
plt.show()