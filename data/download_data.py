"""
Download APTOS 2019 Diabetic Retinopathy dataset from Kaggle.
Prerequisites:
  1. pip install kaggle
  2. Place kaggle.json in ~/.kaggle/
"""

import os
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).parent


def download_dataset():
    images_dir = DATA_DIR / "train_images"
    if images_dir.exists() and len(list(images_dir.glob("*.png"))) > 100:
        print(f"✅ Dataset already exists! ({len(list(images_dir.glob('*.png')))} images)")
        return

    print("📥 Downloading APTOS 2019 dataset from Kaggle...")
    os.system(
        f"kaggle competitions download -c aptos2019-blindness-detection "
        f"--path {DATA_DIR}"
    )

    print("📦 Extracting...")
    for zip_file in DATA_DIR.glob("*.zip"):
        with zipfile.ZipFile(zip_file, "r") as z:
            z.extractall(DATA_DIR)
        zip_file.unlink()

    print(f"✅ Dataset ready! Images: {len(list(images_dir.glob('*.png')))}")


if __name__ == "__main__":
    download_dataset()
