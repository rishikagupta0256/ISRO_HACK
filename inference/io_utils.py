import numpy as np
import cv2
import rasterio
from io import BytesIO

def read_uploaded_ir(file_bytes):
    """
    Converts raw uploaded file bytes into a numpy array our Pipeline can use.
    Handles two cases: a .TIF satellite band file (read via rasterio), or a
    normal image format like PNG/JPG (read via OpenCV) — covers whichever
    format the frontend actually ends up sending.
    """
    try:
        # Try as a GeoTIFF first (our primary expected format)
        with rasterio.MemoryFile(file_bytes) as memfile:
            with memfile.open() as src:
                return src.read(1).astype(np.float32)
    except Exception:
        # Fall back to a normal image format
        arr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Could not read uploaded file as TIFF or standard image.")
        return img.astype(np.float32)

def save_output_image(array_2d_or_3d, output_path):
    """
    Saves a 0-1 float array (grayscale or RGB) as a real PNG file on disk.
    output_path should end in .png. Handles both single-channel (H,W) and
    3-channel (H,W,3) arrays automatically.
    """
    img_uint8 = (np.clip(array_2d_or_3d, 0, 1) * 255).astype(np.uint8)
    if img_uint8.ndim == 3:
        # Convert RGB -> BGR since OpenCV saves in BGR order
        img_uint8 = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, img_uint8)
    return output_path