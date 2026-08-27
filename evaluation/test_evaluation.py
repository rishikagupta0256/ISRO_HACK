import sys
sys.path.append(".")

import torch
import numpy as np
from preprocessing.preprocess import load_processed_band, load_rgb_composite
from training.dataset import extract_patches, train_val_split
from models.generator import GeneratorUNet
from evaluation.metrics import compute_psnr, compute_ssim, measure_inference_time

IR_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B5.TIF"
RED_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B4.TIF"
GREEN_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B3.TIF"
BLUE_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B2.TIF"
MULT, ADD = 2.75e-05, -0.2

# ⚠️ PLACEHOLDER — replace with your actual checkpoint filename if different
WEIGHTS_PATH = "weights/pix2pix_generator.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

generator = GeneratorUNet().to(device)
checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    generator.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")
else:
    generator.load_state_dict(checkpoint)
    print("Loaded raw generator weights")
generator.eval()

ir_full = load_processed_band(IR_PATH, MULT, ADD, target_size=(1024, 1024))
scales = {'B2': (MULT, ADD), 'B3': (MULT, ADD), 'B4': (MULT, ADD)}
rgb_full = load_rgb_composite(RED_PATH, GREEN_PATH, BLUE_PATH, scales, target_size=(1024, 1024))
ir_patches, rgb_patches = extract_patches(ir_full, rgb_full, patch_size=256, stride=64)
_, _, val_ir, val_rgb = train_val_split(ir_patches, rgb_patches, val_fraction=0.15, seed=42)

def colorize_patch(ir_patch):
    ir_tensor = torch.from_numpy(ir_patch * 2 - 1).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        fake_rgb = generator(ir_tensor)
    fake_rgb = fake_rgb.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return (fake_rgb + 1) / 2

psnr_scores, ssim_scores, times = [], [], []

print(f"\nEvaluating {len(val_ir)} validation patches...\n")
print(f"{'Patch':<8}{'PSNR (dB)':<14}{'SSIM':<10}{'Time (s)':<10}")
print("-" * 42)

for i, (ir_p, real_p) in enumerate(zip(val_ir, val_rgb)):
    predicted = colorize_patch(ir_p)
    predicted_clipped = np.clip(predicted, 0, 1)  # guard against tiny float overshoot

    psnr_val = compute_psnr(real_p, predicted_clipped)
    ssim_val = compute_ssim(real_p, predicted_clipped)
    time_val = measure_inference_time(generator, ir_p, device)

    psnr_scores.append(psnr_val)
    ssim_scores.append(ssim_val)
    times.append(time_val)

    print(f"{i:<8}{psnr_val:<14.2f}{ssim_val:<10.3f}{time_val:<10.4f}")

print("-" * 42)
print(f"{'AVERAGE':<8}{np.mean(psnr_scores):<14.2f}{np.mean(ssim_scores):<10.3f}{np.mean(times):<10.4f}")

print("\nNote: FID is not reported — our validation set (~20 patches from one")
print("scene) is far too small for a statistically meaningful FID computation,")
print("which typically requires hundreds-to-thousands of samples. PSNR and")
print("SSIM are the appropriate metrics at this dataset scale.")