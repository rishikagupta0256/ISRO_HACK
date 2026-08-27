import os
import sys
sys.path.append(".")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
import torch
from preprocessing.preprocess import normalize_band, resize_band
from inference.enhance import load_enhancement_model, enhance_ir_image
from inference.colorize import load_colorization_model, colorize_ir_patch

class Pipeline:
    """
    The complete, reusable AI pipeline. Loads both models ONCE when created,
    then process_image() can be called repeatedly without reloading anything —
    this is the object the backend teammate will import and use.
    """
    def __init__(
        self,
        enhancement_weights=os.path.join(PROJECT_ROOT, "weights", "RealESRGAN_x4plus.pth"),
        colorization_weights=os.path.join(PROJECT_ROOT, "weights", "pix2pix_generator.pth"),
        patch_size=(256, 256)
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.patch_size = patch_size

        print("Loading enhancement model...")
        self.enhancer = load_enhancement_model(enhancement_weights)

        print("Loading colorization model...")
        self.colorizer = load_colorization_model(colorization_weights, self.device)

        print("Pipeline ready.")

    def process_image(self, raw_ir_array):
        """
        Main entry point. Takes a RAW single-channel IR array (any reasonable
        numeric range — e.g., straight from rasterio.read(), NOT yet
        normalized) and returns:
            enhanced_ir  : sharpened IR image, values 0-1, larger resolution
            colorized_rgb: predicted RGB image, values 0-1, shape (H,W,3)

        This is the ONLY function the backend needs to call.
        """
        # --- Preprocess: normalize + resize to a consistent shape ---
        normalized = normalize_band(raw_ir_array.astype(np.float32))
        resized = resize_band(normalized, target_size=self.patch_size)

        # --- Branch 1: Enhancement ---
        enhanced_ir = enhance_ir_image(resized, self.enhancer)

        # --- Branch 2: Colorization ---
        colorized_rgb = colorize_ir_patch(resized, self.colorizer, self.device)

        print("\n----- PIPELINE DEBUG -----")
        print("Input:", resized.shape, resized.min(), resized.max())
        print("Enhanced:", enhanced_ir.shape, enhanced_ir.min(), enhanced_ir.max())
        print("Colorized:", colorized_rgb.shape, colorized_rgb.min(), colorized_rgb.max())
        print("--------------------------\n")

        colorized_rgb = cv2.resize(
            colorized_rgb,
            (enhanced_ir.shape[1], enhanced_ir.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )

        return enhanced_ir, colorized_rgb