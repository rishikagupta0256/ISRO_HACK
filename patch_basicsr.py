from pathlib import Path
import sys

site_packages = None

for p in sys.path:
    if "site-packages" in p:
        site_packages = Path(p)
        break

if site_packages is None:
    raise Exception("Couldn't find site-packages")

target = site_packages / "basicsr" / "data" / "degradations.py"

print("Target:", target)

text = target.read_text()

old = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
new = "from torchvision.transforms.functional import rgb_to_grayscale"

if old in text:
    text = text.replace(old, new)
    target.write_text(text)
    print("✅ Patched successfully!")
else:
    print("Already patched.")