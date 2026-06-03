"""PyTorch Dataset for APTOS retinal images."""

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))
from preprocessing import ben_graham_preprocessing, crop_black_border

CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}

CLASS_COLORS = {
    0: "#16a34a",
    1: "#84cc16",
    2: "#f59e0b",
    3: "#f97316",
    4: "#dc2626",
}


class RetinalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: str, transform=None, apply_preprocessing: bool = True):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.apply_preprocessing = apply_preprocessing

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = self.img_dir / f"{row['id_code']}.png"

        img = cv2.imread(str(img_path))
        if img is None:
            img = np.zeros((380, 380, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if self.apply_preprocessing:
                img = ben_graham_preprocessing(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        if self.transform:
            img = self.transform(image=img)["image"]

        label = int(row["diagnosis"]) if "diagnosis" in row else -1
        return img, torch.tensor(label, dtype=torch.long)
