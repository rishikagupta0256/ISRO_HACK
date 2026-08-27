from preprocessing.preprocess import load_processed_band, load_rgb_composite
scales = {
    'B2': (2.75e-05, -0.2),
    'B3': (2.75e-05, -0.2),
    'B4': (2.75e-05, -0.2),
    'B5': (2.75e-05, -0.2),
}
ir_image = load_processed_band("path/to/SR_B5.TIF", *scales['B5'])
rgb_image = load_rgb_composite("path/to/SR_B4.TIF", "path/to/SR_B3.TIF", "path/to/SR_B2.TIF", scales)

print("IR shape:", ir_image.shape, "range:", ir_image.min(), ir_image.max())
print("RGB shape:", rgb_image.shape, "range:", rgb_image.min(), rgb_image.max())

import matplotlib.pyplot as plt
plt.subplot(1, 2, 1); plt.imshow(ir_image, cmap='gray'); plt.title("IR (Band 5)")
plt.subplot(1, 2, 2); plt.imshow(rgb_image); plt.title("RGB composite")
plt.show()