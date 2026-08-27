import sys
sys.path.append(".")

import torch
import matplotlib.pyplot as plt
from preprocessing.preprocess import load_processed_band, load_rgb_composite
from training.dataset import extract_patches, train_val_split
from models.generator import GeneratorUNet
from evaluation.semantic_integrity import extract_edges, rgb_to_grayscale, semantic_consistency_score

IR_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B5.TIF"
RED_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B4.TIF"
GREEN_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B3.TIF"
BLUE_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B2.TIF"
MULT, ADD = 2.75e-05, -0.2
WEIGHTS_PATH = "weights/pix2pix_generator.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

generator = GeneratorUNet().to(device)
checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    generator.load_state_dict(checkpoint["model_state_dict"])
else:
    generator.load_state_dict(checkpoint)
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

# --- Score EVERY validation patch, then visualize a few ---
scores = []
predictions = []
for ir_p in val_ir:
    pred = colorize_patch(ir_p)
    score = semantic_consistency_score(ir_p, pred)
    scores.append(score)
    predictions.append(pred)

print(f"Semantic consistency scores across {len(val_ir)} validation patches:")
for i, s in enumerate(scores):
    print(f"  Patch {i}: {s:.3f}")
print(f"Average score: {sum(scores)/len(scores):.3f}")

# --- Visualize edge alignment for a few patches ---
num_preview = min(3, len(val_ir))
fig, axes = plt.subplots(num_preview, 3, figsize=(10, 10))
for i in range(num_preview):
    idx = i * (len(val_ir) // num_preview) if num_preview > 1 else 0
    ir_edges = extract_edges(val_ir[idx])
    rgb_gray = rgb_to_grayscale(predictions[idx])
    rgb_edges = extract_edges(rgb_gray / 255.0)

    axes[i, 0].imshow(val_ir[idx], cmap='gray'); axes[i, 0].set_title("Input IR")
    axes[i, 1].imshow(ir_edges, cmap='gray'); axes[i, 1].set_title("IR Edges")
    axes[i, 2].imshow(rgb_edges, cmap='gray'); axes[i, 2].set_title(f"Predicted RGB Edges\n(score: {scores[idx]:.3f})")
plt.tight_layout()
plt.show()