# AI Pipeline — Handoff Notes

## What this does
Takes a single-channel infrared satellite image and returns:
1. Enhanced IR (sharpened, higher resolution)
2. Colorized RGB (predicted realistic color)

## Setup
1. Install Python 3.11 (NOT 3.13 — causes install issues).
2. `py -3.11 -m venv venv`
3. `venv\Scripts\activate`
4. `pip install -r requirements.txt`
5. Patch required: in venv/Lib/site-packages/basicsr/data/degradations.py,
   change `from torchvision.transforms.functional_tensor import rgb_to_grayscale`
   to `from torchvision.transforms.functional import rgb_to_grayscale`
6. Place weight files in weights/ folder (see Google Drive link: [https://drive.google.com/file/d/17VhL37_GedGhv_xfDrVKSkKuxY8kHpTd/view?usp=sharing]) it is a zipped folder, you'll need to download it and extract it.
7. Download and extract the "raw" folder from this google drive link: [https://drive.google.com/file/d/1glOtYdnsKdco2Nm0ZBtZmXGK3YA8BcQo/view?usp=sharing]
   and place it inside the "data" folder. 

## The main interface
    from inference.pipeline import Pipeline
    pipeline = Pipeline()                          # load once
    enhanced_ir, colorized_rgb = pipeline.process_image(raw_ir_array)

- Input: raw_ir_array — a 2D numpy array, single channel, any numeric range
- Output: both are numpy float arrays, values 0-1
  - enhanced_ir: shape (H, W)
  - colorized_rgb: shape (H, W, 3)

## Reference Flask app
See app_example.py — a working starting point matching the frontend's
expected /upload endpoint contract (POST file -> JSON with image URLs).

## Known limitations
- Trained on one Landsat scene — best results on visually similar terrain.
- Minor color fringing at image edges/mask boundaries.
- Colorization quality: PSNR ~28.5 dB, SSIM ~0.735 on validation patches.