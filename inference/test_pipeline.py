import sys
sys.path.append(".")

import rasterio
import matplotlib.pyplot as plt
from inference.pipeline import Pipeline

# ⚠️ PLACEHOLDER — replace with an actual IR band file path you want to test
TEST_IR_PATH = "data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B5.TIF"

# --- Read a raw band directly, simulating what a fresh unseen image looks like ---
with rasterio.open(TEST_IR_PATH) as src:
    raw_ir = src.read(1)

pipeline = Pipeline()  # loads both models once
enhanced_ir, colorized_rgb = pipeline.process_image(raw_ir)

print("Enhanced IR shape:", enhanced_ir.shape)
print("Colorized RGB shape:", colorized_rgb.shape)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(raw_ir, cmap='gray'); axes[0].set_title("Raw Input IR")
axes[1].imshow(enhanced_ir, cmap='gray'); axes[1].set_title("Enhanced IR (Output 1)")
axes[2].imshow(colorized_rgb); axes[2].set_title("Colorized RGB (Output 2)")
plt.tight_layout()
plt.show()