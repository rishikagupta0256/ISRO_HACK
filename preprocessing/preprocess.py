import rasterio
import numpy as np
import cv2

def read_band(filepath):
    """
    Reads one Landsat band file and returns it as a numpy array of raw integers.
    rasterio understands satellite-specific metadata that normal image
    libraries (like PIL) don't, so it's the standard tool for this.
    """
    with rasterio.open(filepath) as src:
        band = src.read(1)  # band index 1 = the only channel in this file
    return band.astype(np.float32)

def apply_scaling(raw_band, mult, add):
    """
    Converts raw stored integers into true physical reflectance using
    Landsat's official formula (values come from the MTL.txt metadata file).
    Without this step, your pixel values are meaningless scaled integers.
    """
    return raw_band * mult + add

def normalize_band(band, low_percentile=2, high_percentile=98):
    """
    Clips extreme outlier pixels (sensor noise, glare) to the 2nd-98th
    percentile range before scaling to 0-1. A naive min-max normalize
    would let a single bad pixel wreck the whole image's contrast.
    """
    p_low, p_high = np.percentile(band, (low_percentile, high_percentile))
    band_clipped = np.clip(band, p_low, p_high)
    return (band_clipped - p_low) / (p_high - p_low + 1e-8)

def resize_band(band, target_size=(256, 256)):
    """
    Standardizes every image to the same shape, since models process
    data in fixed-size batches. INTER_AREA is the best interpolation
    method specifically when shrinking images.
    """
    return cv2.resize(band, target_size, interpolation=cv2.INTER_AREA)

def load_processed_band(filepath, mult, add, target_size=(256, 256)):
    """Full pipeline for one band: read -> scale -> normalize -> resize."""
    raw = read_band(filepath)
    scaled = apply_scaling(raw, mult, add)
    norm = normalize_band(scaled)
    return resize_band(norm, target_size)

def load_rgb_composite(red_path, green_path, blue_path, scales, target_size=(256, 256)):
    """
    Combines three separate grayscale band files into one 3-channel RGB
    image — this becomes your ground-truth training target.
    'scales' is a dict like {'B4': (mult, add), 'B3': (...), 'B2': (...)}
    """
    r = load_processed_band(red_path, *scales['B4'], target_size)
    g = load_processed_band(green_path, *scales['B3'], target_size)
    b = load_processed_band(blue_path, *scales['B2'], target_size)
    return np.stack([r, g, b], axis=-1)  # shape becomes (H, W, 3)