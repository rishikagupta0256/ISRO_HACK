import os
import zipfile
import gdown

FILE_ID = "17VhL37_GedGhv_xfDrVKSkKuxY8kHpTd"

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

ZIP_PATH = os.path.join(
    PROJECT_ROOT,
    "weights.zip"
)

CHECK_FILE = os.path.join(
    PROJECT_ROOT,
    "weights",
    "RealESRGAN_x4plus.pth"
)

if not os.path.exists(CHECK_FILE):

    print("Downloading weights...")

    gdown.download(
        id=FILE_ID,
        output=ZIP_PATH,
        quiet=False
    )

    print("Extracting...")

    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(PROJECT_ROOT)

    os.remove(ZIP_PATH)

    print("Weights ready!")

else:

    print("Weights already exist.")