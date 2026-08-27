import sys
sys.path.append(".")

import torch
import matplotlib.pyplot as plt
from preprocessing.preprocess import load_processed_band, load_rgb_composite
from training.dataset import extract_patches, train_val_split
from models.generator import GeneratorUNet

# Placeholders — replace with YOUR actual file paths and MTL.txt values
IR_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B5.TIF"
RED_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B4.TIF"
GREEN_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B3.TIF"
BLUE_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B2.TIF"
MULT, ADD = 2.75e-05, -0.2
WEIGHTS_PATH = "weights/pix2pix_generator.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load the trained generator (unchanged weights) ---
generator = GeneratorUNet().to(device)
checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    generator.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")
else:
    generator.load_state_dict(checkpoint)
    print("Loaded raw generator weights")
generator.eval()

# --- Rebuild patches EXACTLY as training did: patch_size=256, stride=64 ---
ir_full = load_processed_band(IR_PATH, MULT, ADD, target_size=(1024, 1024))
scales = {'B2': (MULT, ADD), 'B3': (MULT, ADD), 'B4': (MULT, ADD)}
rgb_full = load_rgb_composite(RED_PATH, GREEN_PATH, BLUE_PATH, scales, target_size=(1024, 1024))
ir_patches, rgb_patches = extract_patches(ir_full, rgb_full, patch_size=256, stride=64)

# Apply the SAME split logic as training would use, to isolate a "held-out-ish" set
train_ir, train_rgb, val_ir, val_rgb = train_val_split(ir_patches, rgb_patches, val_fraction=0.15, seed=42)
print(f"Total patches: {len(ir_patches)} | Train: {len(train_ir)} | Validation: {len(val_ir)}")

def colorize_patch(ir_patch):
    ir_tensor = torch.from_numpy(ir_patch * 2 - 1).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        fake_rgb = generator(ir_tensor)
    fake_rgb = fake_rgb.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return (fake_rgb + 1) / 2

# --- Preview VALIDATION patches only — this is the honest generalization check ---
num_preview = min(3, len(val_ir))
fig, axes = plt.subplots(num_preview, 3, figsize=(10, 10))
for i in range(num_preview):
    idx = i * (len(val_ir) // num_preview) if num_preview > 1 else 0
    predicted = colorize_patch(val_ir[idx])

    axes[i, 0].imshow(val_ir[idx], cmap='gray'); axes[i, 0].set_title("Input IR (val)")
    axes[i, 1].imshow(predicted); axes[i, 1].set_title("Predicted RGB")
    axes[i, 2].imshow(val_rgb[idx]); axes[i, 2].set_title("Real RGB (ground truth)")
plt.tight_layout()
plt.show()