import sys
sys.path.append(".")  # allows imports from project root when run from inference/ folder

import matplotlib.pyplot as plt
from preprocessing.preprocess import load_processed_band
from inference.enhance import load_enhancement_model, enhance_ir_image

# Placeholder — replace with your actual downloaded band file path
IR_BAND_PATH = r"data/raw/LC08_L2SP_147040_20260217_20260221_02_T1_SR_B5.TIF"
MULT, ADD = 2.75E-05, -0.2  # Placeholder — replace with YOUR actual MTL.txt values

ir_image = load_processed_band(IR_BAND_PATH, MULT, ADD)

print("Loading enhancement model (may take 10-30 seconds)...")
upsampler = load_enhancement_model("weights/RealESRGAN_x4plus.pth")

print("Running enhancement...")
enhanced = enhance_ir_image(ir_image, upsampler)

print("Original shape:", ir_image.shape)
print("Enhanced shape:", enhanced.shape)

plt.subplot(1, 2, 1); plt.imshow(ir_image, cmap='gray'); plt.title("Original IR")
plt.subplot(1, 2, 2); plt.imshow(enhanced, cmap='gray'); plt.title("Enhanced IR")
plt.show()