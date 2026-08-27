import os
import numpy as np
import cv2
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_enhancement_model(weights_path=None):
    """
    Loads the pretrained Real-ESRGAN model into memory ONCE.
    """

    if weights_path is None:
        weights_path = os.path.join(
            PROJECT_ROOT,
            "weights",
            "RealESRGAN_x4plus.pth"
        )

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4
    )

    print("Loading weights from:", weights_path)
    upsampler = RealESRGANer(
        scale=4,
        model_path=weights_path,
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=False
    )

    return upsampler


def enhance_ir_image(ir_image, upsampler):

    ir_uint8 = (ir_image * 255).clip(0, 255).astype(np.uint8)

    fake_rgb = cv2.cvtColor(ir_uint8, cv2.COLOR_GRAY2BGR)

    enhanced_rgb, _ = upsampler.enhance(fake_rgb, outscale=4)

    enhanced_gray = cv2.cvtColor(enhanced_rgb, cv2.COLOR_BGR2GRAY)

    enhanced_norm = enhanced_gray.astype(np.float32) / 255.0

    return enhanced_norm