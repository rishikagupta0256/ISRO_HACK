import time
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def compute_psnr(real_rgb, predicted_rgb):
    """
    Computes PSNR between the real and predicted RGB images.
    Both images must be in the same value range — we use [0, 1] float,
    matching our preprocessing convention throughout the project.
    data_range=1.0 tells skimage the maximum possible pixel value,
    which the PSNR formula needs to correctly scale its result.
    """
    return peak_signal_noise_ratio(real_rgb, predicted_rgb, data_range=1.0)

def compute_ssim(real_rgb, predicted_rgb):
    """
    Computes SSIM between the real and predicted RGB images.
    channel_axis=2 tells skimage that our array's last dimension (index 2)
    is the color channel (shape is H, W, 3) — required for multi-channel
    images so SSIM is computed correctly per-channel and averaged.
    """
    return structural_similarity(real_rgb, predicted_rgb, data_range=1.0, channel_axis=2)

def measure_inference_time(generator, ir_patch, device):
    """
    Times a single forward pass through the generator, in seconds.
    We import torch inside the function to keep this file's dependencies
    minimal for anyone who only wants the PSNR/SSIM functions.
    """
    import torch
    ir_tensor = torch.from_numpy(ir_patch * 2 - 1).float().unsqueeze(0).unsqueeze(0).to(device)
    start = time.time()
    with torch.no_grad():
        _ = generator(ir_tensor)
    end = time.time()
    return end - start