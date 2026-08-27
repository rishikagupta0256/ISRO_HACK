# Environment Setup — ISRO IR Pipeline

## Python Version
Use Python 3.11 specifically (NOT 3.13 — basicsr's setup.py breaks on it).

## Create & activate venv
py -3.11 -m venv venv
venv\Scripts\activate

## Install order
pip install rasterio opencv-python numpy matplotlib
pip install realesrgan basicsr torch torchvision

## Required post-install patch
File: venv/Lib/site-packages/basicsr/data/degradations.py
Change:  from torchvision.transforms.functional_tensor import rgb_to_grayscale
To:      from torchvision.transforms.functional import rgb_to_grayscale
(Needed every time the venv is recreated from scratch.)

## Known-working scaling values (this project's scene)
MULT = 2.75e-05
ADD = -0.2