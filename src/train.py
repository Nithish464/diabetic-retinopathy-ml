"""
EfficientNet-B4 training pipeline for diabetic retinopathy detection.
Uses class weights + label smoothing + cosine LR scheduler.
"""

import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from torch.utils.data import DataLoader
from loguru import logger
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))
from preprocessing import get_train_transforms, get_val_transforms
from dataset import RetinalDataset

MODELS_DIR = Path(__file__).parent.parent / "models"
DATA_DIR   = Path(__file__).parent.parent / "data"
MODELS_DIR.mkdir(exist_ok=True)

IMG_SIZE   = 380
BATCH_SIZE = 16
EPOCHS     = 20
LR         = 1e-4
NUM_CLASSES = 5
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_class_weights(df: pd.DataFrame) -> torch.Tensor:
    """Compute inverse frequency weights for imbalanced classes."""
    counts = df["diagnosis"].value_counts().sort_index()
    weights = 1.0 / counts
    weights = weights / weights.sum() * NUM_CLASSES
    logger.info(f"Class weights: {weights.tolist()}")
    return torch.FloatTensor(weights.tolist()).to(DEVICE)


def train_epoch(model, loader, optimizer, criterion, scaler) -> dict:
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="Training", leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model(imgs)
            loss    = criterion(outputs, labels)

        if torch.cuda.is_available():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    kappa = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    return {"loss": total_loss / len(loader), "kappa": kappa}


def val_epoch(model, loader, criterion) -> dict:
    model.eval()
    total_loss = 0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Validating", leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            loss    = criterion(outputs, labels)
            total_loss += loss.item()

            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)

    kappa = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    return {
        "loss":   total_loss / len(loader),
        "kappa":  kappa,
        "preds":  all_preds,
        "labels": all_labels,
        "probs":  all_probs,
    }


def train():
    logger.info("=" * 60)
    logger.info("DIABETIC RETINOPATHY — EFFICIENTNET-B4 TRAINING")
    logger.info(f"Device: {DEVICE}")
    logger.info("=" * 60)

    # Load data
    csv_path = DATA_DIR / "train.csv"
    if not csv_path.exists():
        logger.error(f"train.csv not found at {csv_path}")
        logger.error("Run: python data/download_data.py")
        return

    df = pd.read_csv(csv_path)
    logger.info(f"Dataset: {len(df)} images")
    logger.info(f"Class distribution:\n{df['diagnosis'].value_counts().sort_index()}")

    # Stratified split
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["diagnosis"], random_state=42)

    img_dir = DATA_DIR / "train_images"
    train_ds = RetinalDataset(train_df, img_dir, transform=get_train_transforms(IMG_SIZE))
    val_ds   = RetinalDataset(val_df,   img_dir, transform=get_val_transforms(IMG_SIZE))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # Model
    from model import get_model
    model = get_model(num_classes=NUM_CLASSES, pretrained=True).to(DEVICE)

    # Loss + optimizer
    class_weights = get_class_weights(train_df)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler    = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_kappa = 0

    for epoch in range(1, EPOCHS + 1):
        logger.info(f"\nEpoch {epoch}/{EPOCHS}")
        train_m = train_epoch(model, train_loader, optimizer, criterion, scaler)
        val_m   = val_epoch(model, val_loader, criterion)
        scheduler.step()

        logger.info(f"  Train → Loss: {train_m['loss']:.4f} | Kappa: {train_m['kappa']:.4f}")
        logger.info(f"  Val   → Loss: {val_m['loss']:.4f}   | Kappa: {val_m['kappa']:.4f}")

        if val_m["kappa"] > best_kappa:
            best_kappa = val_m["kappa"]
            torch.save(model.state_dict(), MODELS_DIR / "best_model.pth")
            logger.info(f"  ✅ Best model saved! Kappa: {best_kappa:.4f}")

    # Save metadata
    metadata = {
        "model":       "efficientnet_b4",
        "num_classes": NUM_CLASSES,
        "img_size":    IMG_SIZE,
        "best_kappa":  round(best_kappa, 4),
        "class_names": {
            "0": "No DR", "1": "Mild DR", "2": "Moderate DR",
            "3": "Severe DR", "4": "Proliferative DR"
        }
    }
    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"\n✅ Training complete! Best Kappa: {best_kappa:.4f}")


if __name__ == "__main__":
    train()
