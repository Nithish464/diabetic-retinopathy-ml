"""
Retinal image preprocessing pipeline.
Uses Ben Graham's technique to enhance retinal vessel visibility.
"""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path


def ben_graham_preprocessing(image: np.ndarray, sigmaX: int = 10) -> np.ndarray:
    """
    Ben Graham preprocessing — competition-winning technique.
    Subtracts local average color to remove camera artifacts.
    Dramatically improves vessel and lesion visibility.
    """
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.addWeighted(
        image, 4,
        cv2.GaussianBlur(image, (0, 0), sigmaX), -4,
        128
    )
    return image


def crop_black_border(image: np.ndarray, tolerance: int = 7) -> np.ndarray:
    """Remove black borders from retinal fundus images."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = gray > tolerance
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return image[rmin:rmax+1, cmin:cmax+1]


def get_train_transforms(img_size: int = 380) -> A.Compose:
    """Augmentation pipeline for training."""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=45, p=0.5),
        A.OneOf([
            A.GaussNoise(p=1),
            A.GaussianBlur(p=1),
            A.MotionBlur(p=1),
        ], p=0.3),
        A.OneOf([
            A.OpticalDistortion(p=1),
            A.GridDistortion(p=1),
        ], p=0.2),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 380) -> A.Compose:
    """Minimal transforms for validation/test."""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def preprocess_single_image(image_path: str, img_size: int = 380) -> np.ndarray:
    """
    Preprocess a single image for inference.
    Returns: normalized tensor ready for model input.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    img = ben_graham_preprocessing(img)
    img = crop_black_border(img)

    transform = get_val_transforms(img_size)
    transformed = transform(image=img)
    return transformed["image"].unsqueeze(0)  # Add batch dim
