import cv2
import numpy as np

def extract_edges(image_2d):
    """
    Extracts edges from a single-channel (grayscale) image using the Canny
    edge detector. Canny works by finding pixels where brightness changes
    sharply (a strong gradient) — which is exactly what marks the boundary
    of a real object like a road, field, or building outline.

    Input must be 0-255 uint8 (Canny's expected format), and 0-1 float
    images (our preprocessing convention) need converting first.
    """
    img_uint8 = (np.clip(image_2d, 0, 1) * 255).astype(np.uint8)
    edges = cv2.Canny(img_uint8, threshold1=50, threshold2=150)
    return edges  # binary image: 255 where an edge was detected, 0 elsewhere

def rgb_to_grayscale(rgb_image):
    """Collapses a 3-channel RGB image to 1 channel, so we can run the
    same edge detector on both IR (already 1-channel) and predicted RGB."""
    img_uint8 = (np.clip(rgb_image, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)

def semantic_consistency_score(ir_patch, predicted_rgb_patch):
    """
    Measures how well the predicted RGB's structural edges align with the
    input IR's structural edges. We use normalized cross-correlation between
    the two edge maps — a value near 1.0 means edges line up closely
    (strong semantic/structural agreement), near 0.0 means they don't
    correspond at all (potential hallucination or lost structure).
    """
    ir_edges = extract_edges(ir_patch)
    rgb_gray = rgb_to_grayscale(predicted_rgb_patch)
    rgb_edges = extract_edges(rgb_gray / 255.0)

    ir_flat = ir_edges.flatten().astype(np.float32)
    rgb_flat = rgb_edges.flatten().astype(np.float32)

    # Guard against a fully blank edge map (e.g., a totally flat/black patch)
    if ir_flat.std() == 0 or rgb_flat.std() == 0:
        return 0.0

    correlation = np.corrcoef(ir_flat, rgb_flat)[0, 1]
    # corrcoef can return NaN in edge cases; treat that as zero agreement
    return float(correlation) if not np.isnan(correlation) else 0.0