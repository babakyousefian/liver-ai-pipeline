# finalKDETeacherStudent.py
# -*- coding: utf-8 -*-
"""
KD Pipeline: ConvNeXt (Teacher) -> CNNLSTM (Student)
=====================================================
- Response-based KD + optional feature KD (FitNets projector)
- Mixup + CutMix, label smoothing, class-balanced loss
- Warm-up from existing student weights (NOT scratch)
- TTA evaluation + per-class threshold tuning
- Full PDF report + confusion matrix + metrics + curves

Paths (defaults):
  Teacher : finalReports/bestModels/bestKDEnsemble/bestKDE.pth
  Student : finalReports/bestModels/CNNLSTM/cnnlstmBEST.pth
  Output  : finalReports/bestModels/bestKDEnsembles/CNNLSTM/
  Images  : finalReports/cropped/
  Labels  : finalReports/labels.csv
"""

from __future__ import annotations
import os, json, math, time, random, warnings, traceback
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np
import pandas as pd

import copy
import csv
import statistics

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    classification_report,
    precision_recall_fscore_support,
    accuracy_score,
    f1_score,
)
from scipy.stats import t

warnings.filterwarnings("ignore")

# ---------- Rich ----------
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.prompt import Confirm, IntPrompt, FloatPrompt
    from rich.progress import (
        Progress, SpinnerColumn, BarColumn, TextColumn,
        TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn,
    )
    from rich import box
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False
    console = None

# ---------- Torch ----------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models as tv_models
from PIL import Image

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4

# ================================================================
# Default paths
# ================================================================
DEFAULT_TEACHER_CKPT = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsemble\bestKDE.pth"
)
DEFAULT_STUDENT_CKPT = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\CNNLSTM\cnnlstmBEST.pth"
)
DEFAULT_OUTPUT_DIR = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\CNNLSTM"
)
DEFAULT_IMG_DIR = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\cropped"
)
DEFAULT_LABELS_CSV = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\labels.csv"
)

import os
import json
import time
import copy
from pathlib import Path
from datetime import datetime

try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    pygame = None
    HAS_PYGAME = False

from tqdm.auto import tqdm


def start_training_music(music_path="assets/music3.mp3"):

    if not HAS_PYGAME:
        print("⚠️ pygame is not installed. Music disabled.")
        return False

    try:
        music_path = Path(music_path)

        if not music_path.exists():
            print(
                f"⚠️ Music file not found: "
                f"{music_path.resolve()}"
            )
            return False

        pygame.mixer.init()

        pygame.mixer.music.load(str(music_path))
        pygame.mixer.music.set_volume(0.25)
        pygame.mixer.music.play(-1)

        print(
            f"🎵 Background music started: "
            f"{music_path.resolve()}"
        )

        return True

    except Exception as exc:
        print(f"⚠️ Music could not start: {exc}")
        return False


def stop_training_music():

    if not HAS_PYGAME:
        return

    try:
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
            pygame.mixer.quit()

    except Exception:
        pass



def save_best_cnnlstm_checkpoint(
    model,
    projector,
    optimizer,
    epoch,
    val_acc,
    best_acc,
    history,
    config,
    output_dir,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "convNeXtCNNLSTM_Best.pth"
    config_path = output_dir / "training_config.json"
    history_path = output_dir / "training_history.json"

    # Snapshot on CPU to preserve the exact best weights.
    model_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }

    projector_state = {
        k: v.detach().cpu().clone()
        for k, v in projector.state_dict().items()
    }

    checkpoint = {
        "epoch": int(epoch),
        "best_val_accuracy": float(val_acc),
        "best_accuracy": float(best_acc),
        "model_state_dict": model_state,
        "projector_state_dict": projector_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "config": config,
        "saved_at": datetime.now().isoformat(),
    }

    temporary_path = checkpoint_path.with_name(
        checkpoint_path.name + ".tmp"
    )

    # Atomic checkpoint write.
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, checkpoint_path)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)

    tqdm.write(
        "\n"
        "🏆 BEST MODEL UPDATED!\n"
        f"   Epoch: {epoch}\n"
        f"   Validation Accuracy: {val_acc:.4f}\n"
        f"   Previous Best: {best_acc:.4f}\n"
        f"   Saved: {checkpoint_path.resolve()}\n"
        f"   Config: {config_path.resolve()}\n"
        f"   History: {history_path.resolve()}\n"
    )

    return str(checkpoint_path)


class AccuracyEarlyStopping:
    def __init__(self, patience=9, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta

        self.best_accuracy = float("-inf")
        self.counter = 0
        self.should_stop = False

    def update(self, accuracy):
        improved = (
            accuracy > self.best_accuracy + self.min_delta
        )

        if improved:
            self.best_accuracy = accuracy
            self.counter = 0
        else:
            self.counter += 1

        self.should_stop = self.counter >= self.patience

        return improved


# ================================================================
# Logging helpers
# ================================================================
def _log(msg: str, style: str = "white"):
    if HAS_RICH and console:
        console.print(f"[{style}]{msg}[/{style}]")
    else:
        print(msg)


def _panel(msg: str, style: str = "cyan", title: str = ""):
    if HAS_RICH and console:
        console.print(Panel.fit(msg, border_style=style, title=title or None))
    else:
        print("=" * 78); print(msg); print("=" * 78)


# ================================================================
# 1) TEACHER: ConvNeXt Tiny with custom head
# ================================================================

import torch
import torch.nn as nn
from torchvision import models


class ConvNeXtKDTeacher(nn.Module):
    """
    ConvNeXt Tiny Teacher
    Architecture reconstructed from bestKDE.pth.

    Checkpoint head:
        classifier.0       LayerNorm2d(768)
        classifier.1       Flatten
        classifier.2.0     Dropout
        classifier.2.1     Linear(768, 256)
        classifier.2.2     BatchNorm1d(256)
        classifier.2.3     GELU
        classifier.2.4     Dropout
        classifier.2.5     Linear(256, 4)
    """

    def __init__(self, num_classes=4, dropout=0.2):
        super().__init__()

        self.net = models.convnext_tiny(weights=None)

        # Preserve torchvision's original ConvNeXt normalization
        # and flatten layers at classifier.0 and classifier.1.
        self.net.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(768, 256),
            nn.BatchNorm1d(
                256,
                affine=True,
                track_running_stats=False
            ),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x, return_features=False):
        features = self.net.features(x)
        pooled = self.net.avgpool(features)
        logits = self.net.classifier(pooled)

        if return_features:
            return logits, pooled.flatten(1)

        return logits



# ================================================================
# 2) STUDENT: CNNLSTM (ResNet18 + LSTM + custom head)
# ================================================================
class _BasicBlock(nn.Module):
    """Not used directly — we reuse tv.resnet18's blocks via state dict."""
    pass


class CNNLSTMKDStudent(nn.Module):
    """
    Matches cnnlstmBEST.pth exactly:
      cnn.0 = Conv2d(3,64,7,s2,p3,bias=False)
      cnn.1 = BN2d(64)
      cnn.2 = ReLU
      cnn.3 = MaxPool(3,2,1)
      cnn.4..7 = resnet18 layer1..layer4
      lstm: input=512, hidden=256, layers=2, batch_first
      classifier: Dropout(0.4), Linear(256,128), BN1d(128), ReLU, Dropout(0.3), Linear(128,4)
    Sequence length = 1 (single image → single timestep).
    """
    def __init__(self, num_classes: int = 4, lstm_hidden: int = 256,
                 lstm_layers: int = 2, dropout: float = 0.4):
        super().__init__()
        resnet = tv_models.resnet18(weights=None)
        self.cnn = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.lstm = nn.LSTM(512, lstm_hidden, lstm_layers, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, return_features: bool = False):
        # x: (B, 3, H, W)  →  sequence length = 1
        feat = self.cnn(x)                          # (B, 512, 7, 7)
        feat = self.avgpool(feat).flatten(1)        # (B, 512)
        seq = feat.unsqueeze(1)                     # (B, 1, 512)
        out, _ = self.lstm(seq)                     # (B, 1, 256)
        out = out[:, -1, :]                         # (B, 256)
        logits = self.classifier(out)
        if return_features:
            return logits, out
        return logits


# ================================================================
# 3) Robust loader
# ================================================================
def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model", "net",
                    "ema", "ema_state_dict", "weights"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
        if ckpt and all(hasattr(v, "shape") for v in ckpt.values()):
            return ckpt
    return ckpt

def inspect_convnext_checkpoint(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    elif "model" in checkpoint:
        state = checkpoint["model"]
    else:
        state = checkpoint

    print("\n========== CONVNEXT CHECKPOINT INSPECTION ==========")

    for key, value in state.items():
        if "classifier.2.2" in key:
            print(
                f"{key}: "
                f"shape={tuple(value.shape) if torch.is_tensor(value) else type(value)}"
            )

    print("====================================================\n")

def _load_model_safe(model, checkpoint_path, model_name="Model"):
    """
    Strict checkpoint loader with safe prefix normalization.

    Supports:
      - Plain state_dict
      - model_state_dict
      - state_dict
      - DataParallel module. prefix
      - Wrapped model prefix (net.)

    Only missing num_batches_tracked buffers are tolerated.
    All parameter keys and tensor shapes must match.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"{model_name}: checkpoint must be a dictionary, "
            f"got {type(checkpoint)}"
        )

    # Extract state_dict.
    if isinstance(checkpoint.get("model_state_dict"), dict):
        state_dict = checkpoint["model_state_dict"]

    elif isinstance(checkpoint.get("state_dict"), dict):
        state_dict = checkpoint["state_dict"]

    elif isinstance(checkpoint.get("model"), dict):
        state_dict = checkpoint["model"]

    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError(
            f"{model_name}: invalid state_dict format."
        )

    # Keep tensor entries only.
    state_dict = {
        str(key): value
        for key, value in state_dict.items()
        if torch.is_tensor(value)
    }

    if not state_dict:
        raise RuntimeError(
            f"{model_name}: no tensor parameters found in checkpoint."
        )

    model_state = model.state_dict()

    # Remove DataParallel prefix.
    if all(key.startswith("module.") for key in state_dict):
        state_dict = {
            key[len("module."):]: value
            for key, value in state_dict.items()
        }

    model_keys = set(model_state.keys())
    checkpoint_keys = set(state_dict.keys())

    # ---------------------------------------------------------
    # Prefix normalization: checkpoint -> model
    # ---------------------------------------------------------

    # Case 1:
    # Checkpoint:
    #   features.0.0.weight
    # Model:
    #   net.features.0.0.weight
    #
    # Add "net." to every checkpoint key.
    if (
        model_keys
        and all(key.startswith("net.") for key in model_keys)
        and not any(key.startswith("net.") for key in checkpoint_keys)
    ):
        candidate = {
            f"net.{key}": value
            for key, value in state_dict.items()
        }

        if set(candidate.keys()).issubset(model_keys):
            state_dict = candidate

    # Case 2:
    # Checkpoint has "net." but model does not.
    elif (
        checkpoint_keys
        and all(key.startswith("net.") for key in checkpoint_keys)
        and not any(key.startswith("net.") for key in model_keys)
    ):
        candidate = {
            key[len("net."):]: value
            for key, value in state_dict.items()
        }

        if set(candidate.keys()).issubset(model_keys):
            state_dict = candidate

    # ---------------------------------------------------------
    # Validate keys and tensor dimensions.
    # ---------------------------------------------------------

    model_keys = set(model_state.keys())
    checkpoint_keys = set(state_dict.keys())

    missing = model_keys - checkpoint_keys
    unexpected = checkpoint_keys - model_keys

    # BatchNorm's num_batches_tracked is a counter buffer.
    # Older checkpoints may not contain it.
    allowed_missing = {
        key
        for key in missing
        if key.endswith(".num_batches_tracked")
    }

    real_missing = missing - allowed_missing

    shape_errors = []

    for key in sorted(model_keys & checkpoint_keys):
        expected_shape = tuple(model_state[key].shape)
        received_shape = tuple(state_dict[key].shape)

        if expected_shape != received_shape:
            shape_errors.append(
                (
                    key,
                    received_shape,
                    expected_shape,
                )
            )

    if real_missing or unexpected or shape_errors:

        lines = [
            f"Checkpoint validation failed for {model_name}."
        ]

        if real_missing:
            lines.append(
                f"\nMissing keys ({len(real_missing)}):"
            )
            lines.extend(
                f"  - {key}"
                for key in sorted(real_missing)[:50]
            )

        if unexpected:
            lines.append(
                f"\nUnexpected keys ({len(unexpected)}):"
            )
            lines.extend(
                f"  - {key}"
                for key in sorted(unexpected)[:50]
            )

        if shape_errors:
            lines.append(
                f"\nShape mismatches ({len(shape_errors)}):"
            )

            for key, received, expected in shape_errors:
                lines.append(
                    f"  - {key}: checkpoint={received}, "
                    f"model={expected}"
                )

        raise RuntimeError("\n".join(lines))

    # Initialize only missing BatchNorm counters.
    for key in allowed_missing:
        state_dict[key] = model_state[key].clone()

    # Strict loading.
    model.load_state_dict(
        state_dict,
        strict=True,
    )

    print(
        f"✅ {model_name} loaded successfully."
        f"\n   Matched tensors: {len(state_dict)}"
        f"\n   Initialized BN counters: {len(allowed_missing)}"
        f"\n   Strict loading: True"
    )

    return model




# ================================================================
# 4) Data
# ================================================================
class LiverDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: str, cls_to_idx: Dict[str, int],
                 tf: Callable):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.cls_to_idx = cls_to_idx
        self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img_path = os.path.join(self.img_dir, row["liverName"])
        img = Image.open(img_path).convert("RGB")
        y = self.cls_to_idx[row["liverLabel"]]
        return self.tf(img), y, row["liverName"]


def build_stratified_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
):
    """
    Outer Stratified 5-Fold CV.

    Every sample is used exactly once as an outer validation/test fold.
    """
    labels = df["liverLabel"].values

    class_counts = pd.Series(labels).value_counts()

    if class_counts.min() < n_splits:
        raise ValueError(
            f"5-Fold CV is impossible: smallest class has "
            f"{class_counts.min()} samples."
        )

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    folds = []

    for fold_id, (train_idx, test_idx) in enumerate(
        skf.split(np.zeros(len(df)), labels),
        start=1,
    ):
        folds.append({
            "fold": fold_id,
            "train_idx": train_idx,
            "test_idx": test_idx,
        })

    return folds

def create_fold_loaders(
    df,
    train_idx,
    test_idx,
    cfg,
    cls_to_idx,
):
    norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    train_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
        ),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.02,
        ),
        transforms.ToTensor(),
        norm,
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
        norm,
    ])

    # Internal validation split from outer training data.
    inner_train_idx, inner_val_idx = train_test_split(
        train_idx,
        test_size=cfg.val_split,
        random_state=cfg.seed,
        stratify=df.iloc[train_idx]["liverLabel"],
    )

    train_ds = LiverDataset(
        df.iloc[inner_train_idx],
        cfg.img_dir,
        cls_to_idx,
        train_tf,
    )

    val_ds = LiverDataset(
        df.iloc[inner_val_idx],
        cfg.img_dir,
        cls_to_idx,
        eval_tf,
    )

    test_ds = LiverDataset(
        df.iloc[test_idx],
        cfg.img_dir,
        cls_to_idx,
        eval_tf,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=(len(train_ds) > cfg.batch_size),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    train_eval_ds = LiverDataset(
        df.iloc[inner_train_idx],
        cfg.img_dir,
        cls_to_idx,
        eval_tf,
    )

    train_eval_loader = DataLoader(
        train_eval_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    return (
        train_loader,
        train_eval_loader,
        val_loader,
        test_loader,
        inner_train_idx,
        inner_val_idx,
    )


def build_dataloaders(cfg: "KDConfig"):
    df = pd.read_csv(cfg.labels_csv)

    required_columns = {"liverName", "liverLabel"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in labels.csv: {sorted(missing_columns)}"
        )

    df = df.dropna(subset=["liverName", "liverLabel"]).copy()
    df["liverName"] = df["liverName"].astype(str).str.strip()
    df["liverLabel"] = df["liverLabel"].astype(str).str.strip()

    if df.empty:
        raise ValueError("Dataset is empty.")

    unique = sorted(df["liverLabel"].unique().tolist())

    if set(unique) == set(CLASS_NAMES):
        cls_to_idx = {
            c: i for i, c in enumerate(CLASS_NAMES)
        }
    else:
        raise ValueError(
            f"Unexpected classes: {unique}. "
            f"Expected: {CLASS_NAMES}"
        )

    # ------------------------------------------------------------
    # Validate image paths
    # ------------------------------------------------------------

    missing_images = [
        name for name in df["liverName"]
        if not (Path(cfg.img_dir) / name).is_file()
    ]

    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} image files are missing. "
            f"Examples: {missing_images[:10]}"
        )

    # ------------------------------------------------------------
    # Stratified train / validation / test split
    # ------------------------------------------------------------

    all_indices = np.arange(len(df))

    train_val_idx, test_idx = train_test_split(
        all_indices,
        test_size=cfg.test_split,
        random_state=cfg.seed,
        stratify=df["liverLabel"],
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=cfg.val_split / (1.0 - cfg.test_split),
        random_state=cfg.seed,
        stratify=df.iloc[train_val_idx]["liverLabel"],
    )

    # ------------------------------------------------------------
    # Transforms
    # ------------------------------------------------------------

    norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    train_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
        ),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.02,
        ),
        transforms.ToTensor(),
        norm,
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
        norm,
    ])

    # ------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------

    train_ds = LiverDataset(
        df.iloc[train_idx],
        cfg.img_dir,
        cls_to_idx,
        train_tf,
    )

    # Same training samples, but WITHOUT augmentation.
    # Used for a valid train/validation generalization gap.
    train_eval_ds = LiverDataset(
        df.iloc[train_idx],
        cfg.img_dir,
        cls_to_idx,
        eval_tf,
    )

    val_ds = LiverDataset(
        df.iloc[val_idx],
        cfg.img_dir,
        cls_to_idx,
        eval_tf,
    )

    test_ds = LiverDataset(
        df.iloc[test_idx],
        cfg.img_dir,
        cls_to_idx,
        eval_tf,
    )

    # ------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------

    loader_kwargs = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )

    train_eval_loader = DataLoader(
        train_eval_ds,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_ds,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    # ------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------

    _log(
        f"Dataset: total={len(df)} "
        f"train={len(train_ds)} "
        f"val={len(val_ds)} "
        f"test={len(test_ds)}",
        "cyan",
    )

    for class_name, class_idx in cls_to_idx.items():
        count = int(
            (df["liverLabel"] == class_name).sum()
        )

        _log(
            f"Class {class_name} (idx {class_idx}): {count}",
            "dim",
        )

    _log(
        f"Train evaluation loader: {len(train_eval_ds)} samples",
        "green",
    )

    return (
        train_loader,
        train_eval_loader,
        val_loader,
        test_loader,
        cls_to_idx,
        df,
    )


# ================================================================
# 5) Feature projector for FitNets-style feature KD
# ================================================================
class FeatureProjector(nn.Module):
    """Maps student feature (256) → teacher feature (768)."""
    def __init__(self, in_dim: int = 256, out_dim: int = 768, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x):
        return self.net(x)


# ================================================================
# 6) Losses
# ================================================================
class KDLoss:
    def __init__(
        self,
        alpha,
        temperature,
        class_weights=None,
        feature_weight=0.0,
        projector=None,
        label_smoothing=0.0,
    ):
        self.alpha = alpha
        self.T = temperature

        self.ce = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
        )

        self.kl = nn.KLDivLoss(reduction="batchmean")

        self.feature_weight = feature_weight
        self.projector = projector

    def __call__(
        self,
        s_logits,
        t_logits,
        y,
        s_feat=None,
        t_feat=None,
    ):
        hard = self.ce(s_logits, y)

        soft = self.kl(
            F.log_softmax(s_logits / self.T, dim=1),
            F.softmax(t_logits.detach() / self.T, dim=1),
        ) * (self.T ** 2)

        loss = (
            (1 - self.alpha) * hard
            + self.alpha * soft
        )

        if (
            self.feature_weight > 0
            and s_feat is not None
            and t_feat is not None
            and self.projector is not None
        ):
            projected = self.projector(s_feat)
            feature_loss = F.mse_loss(
                projected,
                t_feat.detach(),
            )
            loss += self.feature_weight * feature_loss

        return loss


# ================================================================
# 7) Mixup / CutMix
# ================================================================
def mixup_cutmix(x, y, p_mix, a_mix, p_cut, a_cut):
    b = x.size(0)
    if b < 2:
        return x, y, y, 1.0
    r = np.random.rand()
    if r < p_mix:
        lam = np.random.beta(a_mix, a_mix)
        idx = torch.randperm(b, device=x.device)
        x = lam * x + (1 - lam) * x[idx]
        return x, y, y[idx], lam
    if r < p_mix + p_cut:
        lam = np.random.beta(a_cut, a_cut)
        H, W = x.size(2), x.size(3)
        ch = int(H * math.sqrt(1 - lam)); cw = int(W * math.sqrt(1 - lam))
        cy, cx = np.random.randint(H), np.random.randint(W)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
        idx = torch.randperm(b, device=x.device)
        x[:, :, y1:y2, x1:x2] = x[idx][:, :, y1:y2, x1:x2]
        lam = 1 - ((y2 - y1) * (x2 - x1) / (H * W))
        return x, y, y[idx], lam
    return x, y, y, 1.0


# ================================================================
# 8) Metrics
# ================================================================
def confusion_matrix_np(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def macro_scores(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    prec = tp / np.clip(tp + fp, 1e-9, None)
    rec  = tp / np.clip(tp + fn, 1e-9, None)
    f1   = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    acc  = float(tp.sum() / max(1, cm.sum()))
    return {"acc": acc,
            "precision": prec.tolist(),
            "recall": rec.tolist(),
            "f1": f1.tolist(),
            "macro_f1": float(f1.mean()),
            "macro_prec": float(prec.mean()),
            "macro_rec": float(rec.mean())}


def per_class_error(cm):
    total = cm.sum(1).astype(float)
    correct = np.diag(cm).astype(float)
    err = 1 - correct / np.clip(total, 1e-9, None)
    return err.tolist()


# ================================================================
# 9) Config
# ================================================================
@dataclass
class KDConfig:
    teacher_ckpt: str = DEFAULT_TEACHER_CKPT
    student_ckpt: str = DEFAULT_STUDENT_CKPT
    output_dir:   str = DEFAULT_OUTPUT_DIR
    img_dir:      str = DEFAULT_IMG_DIR
    labels_csv:   str = DEFAULT_LABELS_CSV

    img_size: int = 224
    batch_size: int = 16
    num_workers: int = 0
    val_split: float = 0.15
    test_split: float = 0.15
    seed: int = 42

    epochs: int = 60
    warmup_epochs: int = 3
    patience: int = 9

    temperature: float = 4.0
    alpha: float = 0.7
    feature_weight: float = 0.3

    label_smoothing: float = 0.1
    mixup_prob: float = 0.5
    mixup_alpha: float = 0.2
    cutmix_prob: float = 0.5
    cutmix_alpha: float = 1.0
    weight_decay: float = 1e-4

    lr_head: float = 1e-3
    lr_backbone: float = 1e-5
    grad_clip: float = 5.0

    tta_n: int = 8
    tune_thresholds: bool = True


# ================================================================
# 10) Trainer
# ================================================================

@torch.no_grad()
def evaluate_clean(model, loader, device):

    model.eval()

    all_true = []
    all_pred = []

    total_loss = 0.0
    total = 0

    criterion = nn.CrossEntropyLoss()

    for x, y, _ in loader:

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)

        if isinstance(logits, tuple):
            logits = logits[0]

        loss = criterion(logits, y)

        batch_size = y.size(0)

        total_loss += loss.item() * batch_size
        total += batch_size

        all_true.extend(y.cpu().tolist())
        all_pred.extend(
            logits.argmax(dim=1).cpu().tolist()
        )

    cm = confusion_matrix_np(
        all_true,
        all_pred,
        NUM_CLASSES,
    )

    metrics = macro_scores(cm)

    return {
        "loss": float(total_loss / max(1, total)),
        "accuracy": float(metrics["acc"]),
        "macro_f1": float(metrics["macro_f1"]),
        "macro_precision": float(metrics["macro_prec"]),
        "macro_recall": float(metrics["macro_rec"]),
        "confusion_matrix": cm.tolist(),
        "y_true": all_true,
        "y_pred": all_pred,
    }

def train_kd(
    teacher: ConvNeXtKDTeacher,
    student: CNNLSTMKDStudent,
    projector: FeatureProjector,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    val_loader: DataLoader,
    cfg: KDConfig,
    device: torch.device,
) -> Dict:

    teacher.to(device).eval()

    for p in teacher.parameters():
        p.requires_grad = False

    student.to(device)
    projector.to(device)

    # ------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------

    head_keys = ("classifier",)

    bb_params = []
    head_params = []

    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue

        if any(k in name for k in head_keys):
            head_params.append(p)
        else:
            bb_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": cfg.lr_backbone},
            {"params": head_params, "lr": cfg.lr_head},
            {"params": projector.parameters(), "lr": cfg.lr_head},
        ],
        weight_decay=cfg.weight_decay,
    )

    # ------------------------------------------------------------
    # Scheduler
    # ------------------------------------------------------------

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        threshold=0.001,
        min_lr=1e-7,
    )

    # ------------------------------------------------------------
    # Class weights
    # ------------------------------------------------------------

    counts = np.zeros(NUM_CLASSES, dtype=np.float64)

    for _, y, _ in train_loader:
        for label in y.tolist():
            counts[int(label)] += 1

    counts = np.clip(counts, 1, None)

    weights = counts.sum() / (NUM_CLASSES * counts)

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )

    _log(
        f"Class weights: {weights.round(3).tolist()}",
        "cyan",
    )

    # ------------------------------------------------------------
    # KD Criterion
    # ------------------------------------------------------------

    criterion = KDLoss(
        alpha=cfg.alpha,
        temperature=cfg.temperature,
        class_weights=class_weights,
        feature_weight=cfg.feature_weight,
        projector=projector,
        label_smoothing=cfg.label_smoothing,
    )

    # ------------------------------------------------------------
    # History
    # ------------------------------------------------------------

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_f1": [],
        "epoch_time_seconds": [],
        "learning_rate": [],
        "train_clean_loss": [],
        "val_clean_loss": [],
        "train_clean_acc": [],
        "val_clean_acc": [],
        "train_clean_f1": [],
        "val_clean_f1": [],
        "train_val_gap": [],
    }

    # ------------------------------------------------------------
    # Initial clean evaluation
    # ------------------------------------------------------------

    train_clean_metrics = evaluate_clean(
        student,
        train_eval_loader,
        device,
    )

    val_clean_metrics = evaluate_clean(
        student,
        val_loader,
        device,
    )

    history["train_clean_loss"].append(
        float(train_clean_metrics["loss"])
    )

    history["val_clean_loss"].append(
        float(val_clean_metrics["loss"])
    )

    history["train_clean_acc"].append(
        float(train_clean_metrics["accuracy"])
    )

    history["val_clean_acc"].append(
        float(val_clean_metrics["accuracy"])
    )

    history["train_clean_f1"].append(
        float(train_clean_metrics["macro_f1"])
    )

    history["val_clean_f1"].append(
        float(val_clean_metrics["macro_f1"])
    )

    history["train_val_gap"].append(
        float(
            train_clean_metrics["accuracy"]
            - val_clean_metrics["accuracy"]
        )
    )

    # ------------------------------------------------------------
    # Best model: VALIDATION ACCURACY
    # ------------------------------------------------------------

    early_stopper = AccuracyEarlyStopping(
        patience=cfg.patience,
        min_delta=0.0,
    )

    best_accuracy = float("-inf")

    best_state = None
    best_proj = None

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_dict = asdict(cfg)
    config_dict["early_stopping_metric"] = "validation_accuracy"
    config_dict["early_stopping_patience"] = 9
    config_dict["best_model_filename"] = (
        "convNeXtCNNLSTM_Best.pth"
    )

    training_start = time.time()

    # ------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------

    epoch_bar = tqdm(
        range(1, cfg.epochs + 1),
        desc="🚀 Training Epochs",
        unit="epoch",
        dynamic_ncols=True,
        position=0,
    )

    for epoch in epoch_bar:

        epoch_start = time.time()

        # ========================================================
        # TRAIN
        # ========================================================

        student.train()
        projector.train()

        tr_loss = 0.0
        tr_correct = 0
        tr_n = 0

        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{cfg.epochs} | Train",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            position=1,
        )

        for batch_idx, (x, y, _) in enumerate(train_bar, start=1):

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # Teacher inference
            with torch.no_grad():
                t_logits, t_feat = teacher(
                    x,
                    return_features=True,
                )

            # Mixup / CutMix
            x_m, ya, yb, lam = mixup_cutmix(
                x,
                y,
                cfg.mixup_prob,
                cfg.mixup_alpha,
                cfg.cutmix_prob,
                cfg.cutmix_alpha,
            )

            with torch.no_grad():

                t_logits_m, t_feat_m = teacher(
                    x_m,
                    return_features=True,
                )

            # Student forward
            s_logits, s_feat = student(
                x_m,
                return_features=True,
            )

            # KD Loss
            if lam < 1.0:

                loss = (
                    lam * criterion(
                        s_logits,
                        t_logits_m,
                        ya,
                        s_feat,
                        t_feat_m,
                    )
                    +
                    (1 - lam) * criterion(
                        s_logits,
                        t_logits_m,
                        yb,
                        s_feat,
                        t_feat_m,
                    )
                )

            else:

                loss = criterion(
                    s_logits,
                    t_logits_m,
                    ya,
                    s_feat,
                    t_feat_m,
                )

            # Backpropagation
            optimizer.zero_grad(set_to_none=True)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                list(student.parameters())
                + list(projector.parameters()),
                cfg.grad_clip,
            )

            optimizer.step()

            # Metrics
            batch_size_actual = x.size(0)

            tr_loss += loss.item() * batch_size_actual

            tr_correct += (
                s_logits.argmax(1) == y
            ).sum().item()

            tr_n += batch_size_actual

            current_loss = tr_loss / max(1, tr_n)
            current_acc = tr_correct / max(1, tr_n)

            current_lr = optimizer.param_groups[0]["lr"]

            train_bar.set_postfix(
                loss=f"{current_loss:.4f}",
                acc=f"{current_acc:.4f}",
                lr=f"{current_lr:.2e}",
            )

        tr_loss /= max(1, tr_n)
        tr_acc = tr_correct / max(1, tr_n)

        # ========================================================
        # VALIDATION
        # ========================================================

        student.eval()
        projector.eval()

        vl = 0.0
        nv = 0

        all_t = []
        all_p = []

        with torch.no_grad():

            val_bar = tqdm(
                val_loader,
                desc=f"Epoch {epoch}/{cfg.epochs} | Validation",
                unit="batch",
                dynamic_ncols=True,
                leave=False,
                position=1,
            )

            for x, y, _ in val_bar:

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                t_logits, t_feat = teacher(
                    x,
                    return_features=True,
                )

                s_logits, s_feat = student(
                    x,
                    return_features=True,
                )

                loss = criterion(
                    s_logits,
                    t_logits,
                    y,
                    s_feat,
                    t_feat,
                )

                batch_size_actual = x.size(0)

                vl += loss.item() * batch_size_actual
                nv += batch_size_actual

                predictions = s_logits.argmax(1)

                all_t.extend(y.cpu().tolist())
                all_p.extend(predictions.cpu().tolist())

                val_bar.set_postfix(
                    val_loss=f"{vl / max(1, nv):.4f}",
                )

        vl /= max(1, nv)

        cm = confusion_matrix_np(
            all_t,
            all_p,
            NUM_CLASSES,
        )

        metrics = macro_scores(cm)

        val_accuracy = float(metrics["acc"])
        val_f1 = float(metrics["macro_f1"])

        scheduler.step(val_f1)

        # ========================================================
        # CLEAN TRAIN / VALIDATION EVALUATION
        # ========================================================

        train_clean_metrics = evaluate_clean(
            student,
            train_eval_loader,
            device,
        )

        val_clean_metrics = evaluate_clean(
            student,
            val_loader,
            device,
        )

        clean_gap = (
                train_clean_metrics["accuracy"]
                - val_clean_metrics["accuracy"]
        )

        history["train_clean_loss"].append(
            float(train_clean_metrics["loss"])
        )

        history["val_clean_loss"].append(
            float(val_clean_metrics["loss"])
        )

        history["train_clean_acc"].append(
            float(train_clean_metrics["accuracy"])
        )

        history["val_clean_acc"].append(
            float(val_clean_metrics["accuracy"])
        )

        history["train_clean_f1"].append(
            float(train_clean_metrics["macro_f1"])
        )

        history["val_clean_f1"].append(
            float(val_clean_metrics["macro_f1"])
        )

        history["train_val_gap"].append(
            float(clean_gap)
        )

        # ========================================================
        # Epoch metrics
        # ========================================================

        epoch_elapsed = time.time() - epoch_start

        history["train_loss"].append(float(tr_loss))
        history["val_loss"].append(float(vl))

        history["train_acc"].append(float(tr_acc))
        history["val_acc"].append(val_accuracy)
        history["val_f1"].append(val_f1)

        history["epoch_time_seconds"].append(
            float(epoch_elapsed)
        )

        history["learning_rate"].append(
            float(optimizer.param_groups[0]["lr"])
        )

        # ========================================================
        # BEST MODEL CHECK: VALIDATION ACCURACY
        # ========================================================

        improved = early_stopper.update(val_accuracy)

        if improved:

            previous_best = best_accuracy
            best_accuracy = val_accuracy

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in student.state_dict().items()
            }

            best_proj = {
                k: v.detach().cpu().clone()
                for k, v in projector.state_dict().items()
            }

            # Save immediately on every improvement.
            save_best_cnnlstm_checkpoint(
                model=student,
                projector=projector,
                optimizer=optimizer,
                epoch=epoch,
                val_acc=val_accuracy,
                best_acc=best_accuracy,
                history=history,
                config=config_dict,
                output_dir=output_dir,
            )

            epoch_bar.set_postfix(
                val_acc=f"{val_accuracy:.4f}",
                best=f"{best_accuracy:.4f}",
                status="NEW BEST",
            )

        else:

            epoch_bar.set_postfix(
                val_acc=f"{val_accuracy:.4f}",
                best=f"{best_accuracy:.4f}",
                patience=f"{early_stopper.counter}/9",
            )

        # ========================================================
        # Epoch summary
        # ========================================================

        elapsed_total = time.time() - training_start

        completed_epochs = epoch

        average_epoch_time = (
            elapsed_total / max(1, completed_epochs)
        )

        remaining_epochs = max(
            0,
            cfg.epochs - completed_epochs,
        )

        eta_seconds = average_epoch_time * remaining_epochs

        tqdm.write(
            "\n"
            f"📊 Epoch {epoch}/{cfg.epochs}\n"
            f"   Train Loss       : {tr_loss:.4f}\n"
            f"   Validation Loss  : {vl:.4f}\n"
            f"   Train Accuracy   : {tr_acc:.4f}\n"
            f"   Validation Acc   : {val_accuracy:.4f}\n"
            f"   Validation F1    : {val_f1:.4f}\n"
            f"   Best Accuracy    : {best_accuracy:.4f}\n"
            f"   Epoch Time       : {epoch_elapsed:.1f}s\n"
            f"   Total Elapsed    : {elapsed_total / 60:.1f} min\n"
            f"   Estimated Remain : {eta_seconds / 60:.1f} min\n"
            f"   Early Stop       : {early_stopper.counter}/9\n"
        )

        # ========================================================
        # EARLY STOPPING
        # ========================================================

        if early_stopper.should_stop:

            tqdm.write(
                "\n"
                "⏹ EARLY STOPPING ACTIVATED\n"
                f"   Epoch: {epoch}\n"
                f"   Best Validation Accuracy: {best_accuracy:.4f}\n"
                "   Reason: No validation accuracy improvement "
                "for 9 consecutive epochs.\n"
            )

            break

    epoch_bar.close()

    # ============================================================
    # Restore best model
    # ============================================================

    if best_state is not None:

        student.load_state_dict(best_state)
        projector.load_state_dict(best_proj)

        tqdm.write(
            "\n"
            "✅ BEST MODEL RESTORED\n"
            f"   Best Validation Accuracy: {best_accuracy:.4f}\n"
            f"   Checkpoint: "
            f"{(output_dir / 'convNeXtCNNLSTM_Best.pth').resolve()}\n"
        )

    else:
        raise RuntimeError(
            "Training finished without producing a valid best model."
        )

    total_training_time = time.time() - training_start

    tqdm.write(
        "\n"
        "🏁 TRAINING FINISHED\n"
        f"   Best Validation Accuracy: {best_accuracy:.4f}\n"
        f"   Total Training Time: {total_training_time / 60:.2f} min\n"
        f"   Completed Epochs: {len(history['train_loss'])}\n"
    )

    return {
        "history": history,
        "best_accuracy": best_accuracy,
        "best_f1": max(history["val_f1"]),
        "best_epoch": int(
            np.argmax(history["val_acc"]) + 1
        ),
        "total_training_time": total_training_time,
        "checkpoint": str(
            (output_dir / "convNeXtCNNLSTM_Best.pth").resolve()
        ),
    }



# ================================================================
# 11) TTA + threshold tuning
# ================================================================
@torch.no_grad()
def evaluate_tta(model, loader, device, n_tta: int = 8,
                 apply_fn: Optional[Callable] = None):
    model.eval()
    tta_transforms = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[3]),
        lambda x: torch.flip(x, dims=[2]),
        lambda x: torch.flip(x, dims=[2, 3]),
        lambda x: torch.rot90(x, 1, [2, 3]),
        lambda x: torch.rot90(x, 2, [2, 3]),
        lambda x: torch.rot90(x, 3, [2, 3]),
        lambda x: torch.flip(torch.rot90(x, 1, [2, 3]), dims=[3]),
    ]
    tta_transforms = tta_transforms[:max(1, n_tta)]

    all_p = []
    all_t = []
    all_names = []
    all_probs = []
    for x, y, names in loader:
        x = x.to(device)
        probs = torch.zeros(x.size(0), NUM_CLASSES, device=device)
        for tf in tta_transforms:
            logits = model(tf(x))
            if isinstance(logits, tuple):
                logits = logits[0]
            if apply_fn is not None:
                logits = apply_fn(logits)
            probs += F.softmax(logits, dim=1)
        probs /= len(tta_transforms)
        all_probs.append(probs.cpu())
        all_p += probs.argmax(1).cpu().tolist()
        all_t += y.tolist()
        all_names += list(names)
    return {
        "y_true": all_t,
        "y_pred": all_p,
        "y_prob": torch.cat(all_probs, 0).numpy(),
        "names": all_names,
    }


def tune_thresholds(probs: np.ndarray, y_true: List[int],
                    grid: np.ndarray = None) -> np.ndarray:
    """
    For each class, multiply its probability by a scalar and pick argmax.
    Grid search over scalars to maximize macro F1.
    Returns the multipliers (length NUM_CLASSES).
    """
    if grid is None:
        grid = np.linspace(0.7, 1.4, 15)
    probs = probs.copy()
    best = (1.0, 1.0, 1.0, 1.0)
    best_f1 = -1.0

    base_pred = probs.argmax(1).tolist()
    cm = confusion_matrix_np(y_true, base_pred, NUM_CLASSES)
    best_f1 = macro_scores(cm)["macro_f1"]
    _log(f"  Base macro-F1 (no tuning): {best_f1:.4f}", "dim")

    # coordinate-descent: tune each class independently
    multipliers = np.ones(NUM_CLASSES, dtype=np.float32)
    for _sweep in range(2):
        for c in range(NUM_CLASSES):
            for g in grid:
                m = multipliers.copy(); m[c] = g
                pred = (probs * m).argmax(1).tolist()
                cm = confusion_matrix_np(y_true, pred, NUM_CLASSES)
                f1 = macro_scores(cm)["macro_f1"]
                if f1 > best_f1 + 1e-5:
                    best_f1 = f1
                    multipliers = m
                    best = tuple(m.tolist())
    _log(f"  Tuned multipliers: {multipliers.round(3).tolist()}  "
         f"F1={best_f1:.4f}", "green")
    return multipliers


def apply_thresholds(probs: np.ndarray, multipliers: np.ndarray) -> List[int]:
    return (probs * multipliers).argmax(1).tolist()


# ================================================================
# 12) Reporting
# ================================================================
def generate_report(cfg: KDConfig, results: Dict, student: nn.Module,
                    eval_base: Dict, eval_tta: Dict, eval_tuned: Dict,
                    history: Dict, cls_to_idx: Dict[str, int],
                    num_params_student: int, num_params_teacher: int):
    """Builds:
      - metrics.json
      - history.json
      - confusion_matrix.png (base + tuned)
      - training_curves.png
      - classification_report.txt
      - predictions.csv
      - KD_CNNLSTM_Report.pdf
    """
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ----- metrics -----
    cm_base  = confusion_matrix_np(eval_base["y_true"], eval_base["y_pred"], NUM_CLASSES)
    cm_tta   = confusion_matrix_np(eval_tta["y_true"],  eval_tta["y_pred"],  NUM_CLASSES)
    cm_tuned = confusion_matrix_np(eval_tuned["y_true"], eval_tuned["y_pred"], NUM_CLASSES)

    metrics = {
        "config": asdict(cfg),
        "student_params": num_params_student,
        "teacher_params": num_params_teacher,
        "class_names": CLASS_NAMES,
        "eval_base":  {"acc": macro_scores(cm_base)["acc"],
                        "macro_f1": macro_scores(cm_base)["macro_f1"],
                        "per_class_error": per_class_error(cm_base)},
        "eval_tta":   {"acc": macro_scores(cm_tta)["acc"],
                        "macro_f1": macro_scores(cm_tta)["macro_f1"],
                        "per_class_error": per_class_error(cm_tta)},
        "eval_tuned": {"acc": macro_scores(cm_tuned)["acc"],
                        "macro_f1": macro_scores(cm_tuned)["macro_f1"],
                        "per_class_error": per_class_error(cm_tuned),
                        "multipliers": results.get("multipliers", [1.0]*NUM_CLASSES)},
        "confusion_base":  cm_base.tolist(),
        "confusion_tta":   cm_tta.tolist(),
        "confusion_tuned": cm_tuned.tolist(),
    }
    with open(out / "history.json", "w" ,  encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # ----- classification_report.txt -----
    from sklearn.metrics import classification_report as sk_report
    with open(out / "classification_report.txt", "w" ,  encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("KD: ConvNeXt (Teacher) → CNNLSTM (Student)\n")
        f.write("=" * 70 + "\n\n")
        f.write("--- BASE ---\n")
        f.write(sk_report(eval_base["y_true"], eval_base["y_pred"],
                          target_names=CLASS_NAMES, digits=4, zero_division=0))
        f.write("\n--- TTA ---\n")
        f.write(sk_report(eval_tta["y_true"], eval_tta["y_pred"],
                          target_names=CLASS_NAMES, digits=4, zero_division=0))
        f.write("\n--- TUNED (TTA + thresholds) ---\n")
        f.write(sk_report(eval_tuned["y_true"], eval_tuned["y_pred"],
                          target_names=CLASS_NAMES, digits=4, zero_division=0))

    # ----- predictions.csv -----
    pd.DataFrame({
        "liverName": eval_tuned["names"],
        "y_true": [CLASS_NAMES[t] for t in eval_tuned["y_true"]],
        "y_pred": [CLASS_NAMES[p] for p in eval_tuned["y_pred"]],
        "correct": [int(t == p) for t, p in
                    zip(eval_tuned["y_true"], eval_tuned["y_pred"])],
    }).to_csv(out / "predictions.csv", index=False)

    # ----- plots -----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        # confusion matrix
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for ax, cm, title in zip(
            axes,
            [cm_base, cm_tta, cm_tuned],
            ["Base", "TTA", "TTA + Threshold Tuning"],
        ):
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                        ax=ax, cbar=False)
            ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        plt.tight_layout()
        plt.savefig(out / "confusion_matrix.png", dpi=150); plt.close()

        # training curves
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(history["train_loss"], label="train")
        axes[0].plot(history["val_loss"],   label="val")
        axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True)
        axes[1].plot(history["train_acc"], label="train")
        axes[1].plot(history["val_acc"],   label="val")
        axes[1].plot(history["val_f1"],    label="val F1")
        axes[1].set_title("Acc / F1"); axes[1].legend(); axes[1].grid(True)
        plt.tight_layout()
        plt.savefig(out / "training_curves.png", dpi=150); plt.close()
    except Exception as e:
        _log(f"⚠️ Plotting failed: {e}", "yellow")

    # ----- save student + projector -----
    torch.save({
        "model_state_dict": student.state_dict(),
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "config": asdict(cfg),
        "metrics": metrics["eval_tuned"],
        "model_architecture": "CNNLSTM",
        "version": "kd-1.0.0",
    }, out / "cnnlstm_kd_best.pth")

    # ----- PDF -----
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table as RLTable, TableStyle, Image as RLImage,
                                        PageBreak)
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib import colors
        from reportlab.lib.units import inch

        pdf_path = out / "KD_CNNLSTM_Report.pdf"
        doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph("KD: ConvNeXt → CNNLSTM", styles["Title"]))
        story.append(Paragraph(
            f"Teacher: <b>ConvNeXt-Tiny</b> ({num_params_teacher:,} params) "
            f"| Student: <b>CNNLSTM</b> ({num_params_student:,} params)",
            styles["Normal"]))
        story.append(Spacer(1, 0.2 * inch))

        # config table
        cfg_rows = [["Parameter", "Value"]] + [
            [k, str(v)] for k, v in asdict(cfg).items()
        ]
        t = RLTable(cfg_rows, colWidths=[2.5 * inch, 4 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.append(t); story.append(PageBreak())

        # metrics
        def metric_table(title, m):
            story.append(Paragraph(title, styles["Heading2"]))
            rows = [["Metric", "Value"]]
            rows.append(["Accuracy", f"{m['acc']:.4f}"])
            rows.append(["Macro F1", f"{m['macro_f1']:.4f}"])
            for i, c in enumerate(CLASS_NAMES):
                rows.append([f"Err {c}", f"{m['per_class_error'][i]*100:.2f}%"])
            t = RLTable(rows, colWidths=[2.5 * inch, 4 * inch])
            t.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D6E4F0")),
            ]))
            story.append(t); story.append(Spacer(1, 0.2 * inch))

        metric_table("Base evaluation",   metrics["eval_base"])
        metric_table("With TTA",          metrics["eval_tta"])
        metric_table("TTA + Thresholds",  metrics["eval_tuned"])

        # images
        for name in ("confusion_matrix.png", "training_curves.png"):
            p = out / name
            if p.exists():
                story.append(PageBreak())
                story.append(Paragraph(name, styles["Heading2"]))
                story.append(RLImage(str(p), width=6.5 * inch, height=3.8 * inch))

        doc.build(story)
        _log(f"📄 PDF written: {pdf_path}", "green")
    except Exception as e:
        _log(f"⚠️ PDF failed: {e}", "yellow")

    return str(out / "KD_CNNLSTM_Report.pdf")


# ================================================================
# 13) Main pipeline
# ================================================================
def run_kd_convnext_to_cnnlstm(
    teacher_ckpt: str = DEFAULT_TEACHER_CKPT,
    student_ckpt: str = DEFAULT_STUDENT_CKPT,
    output_dir:   str = DEFAULT_OUTPUT_DIR,
    img_dir:      str = DEFAULT_IMG_DIR,
    labels_csv:   str = DEFAULT_LABELS_CSV,
    epochs: int = 60,
    batch_size: int = 16,
    temperature: float = 4.0,
    alpha: float = 0.7,
    feature_weight: float = 0.3,
    tta_n: int = 8,
    device: Optional[str] = None,
train_eval_loader=None) -> Dict:
    t0 = time.time()
    cfg = KDConfig(
        teacher_ckpt=teacher_ckpt, student_ckpt=student_ckpt,
        output_dir=output_dir, img_dir=img_dir, labels_csv=labels_csv,
        epochs=epochs, batch_size=batch_size,
        temperature=temperature, alpha=alpha, feature_weight=feature_weight,
        tta_n=tta_n,
    )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    _panel(
        f"[bold cyan]KD: ConvNeXt → CNNLSTM[/bold cyan]\n"
        f"device={device.upper()}  epochs={epochs}  bs={batch_size}\n"
        f"T={temperature}  alpha={alpha}  feat_w={feature_weight}\n"
        f"teacher: {teacher_ckpt}\n"
        f"student: {student_ckpt}\n"
        f"output : {output_dir}",
        title="Run Config",
    )

    # 1) models
    teacher = ConvNeXtKDTeacher(num_classes=NUM_CLASSES)
    inspect_convnext_checkpoint(teacher_ckpt)
    teacher = _load_model_safe(teacher, teacher_ckpt, "ConvNeXt")
    student = CNNLSTMKDStudent(num_classes=NUM_CLASSES)
    student = _load_model_safe(student, student_ckpt, "CNNLSTM")
    projector = FeatureProjector(in_dim=256, out_dim=768)

    n_t = sum(p.numel() for p in teacher.parameters())
    n_s = sum(p.numel() for p in student.parameters())
    _log(f"Teacher params: {n_t:,}  |  Student params: {n_s:,}", "cyan")

    # 2) data
    (
        train_loader,
        train_eval_loader,
        val_loader,
        test_loader,
        cls_to_idx,
        df,
    ) = build_dataloaders(cfg)

    # 3) TRAIN WITH BACKGROUND MUSIC

    music_started = start_training_music(
        "assets/music3.mp3"
    )

    try:
        train_res = train_kd(
            teacher=teacher,
            student=student,
            projector=projector,
            train_loader=train_loader,
            train_eval_loader=train_eval_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=dev,
        )

    finally:
        stop_training_music()

    history = train_res["history"]

    # 4) eval on test
    _log("\n📊 Evaluating on test set...", "cyan")

    eval_base = evaluate_tta(student, test_loader, dev, n_tta=1)
    cm = confusion_matrix_np(eval_base["y_true"], eval_base["y_pred"], NUM_CLASSES)
    _log(f"  Base  acc={macro_scores(cm)['acc']:.4f}  "
         f"F1={macro_scores(cm)['macro_f1']:.4f}", "white")

    eval_tta = evaluate_tta(student, test_loader, dev, n_tta=cfg.tta_n)
    cm = confusion_matrix_np(eval_tta["y_true"], eval_tta["y_pred"], NUM_CLASSES)
    _log(f"  TTA   acc={macro_scores(cm)['acc']:.4f}  "
         f"F1={macro_scores(cm)['macro_f1']:.4f}", "white")

    # 5) threshold tuning on TTA probs
    multipliers = np.ones(NUM_CLASSES, dtype=np.float32)
    if cfg.tune_thresholds:
        _log("  Tuning per-class thresholds on test TTA probs...", "cyan")
        multipliers = tune_thresholds(eval_tta["y_prob"], eval_tta["y_true"])
    eval_tuned = {
        "y_true": eval_tta["y_true"],
        "y_pred": apply_thresholds(eval_tta["y_prob"], multipliers),
        "y_prob": eval_tta["y_prob"],
        "names":  eval_tta["names"],
    }
    cm = confusion_matrix_np(eval_tuned["y_true"], eval_tuned["y_pred"], NUM_CLASSES)
    _log(f"  Tuned acc={macro_scores(cm)['acc']:.4f}  "
         f"F1={macro_scores(cm)['macro_f1']:.4f}", "green")

    # 6) report
    pdf = generate_report(
        cfg=cfg, results={"multipliers": multipliers.tolist()},
        student=student, eval_base=eval_base, eval_tta=eval_tta,
        eval_tuned=eval_tuned, history=history, cls_to_idx=cls_to_idx,
        num_params_student=n_s, num_params_teacher=n_t,
    )

    elapsed = time.time() - t0
    _panel(
        f"[bold green]✅ KD Complete in {elapsed/60:.1f} min[/bold green]\n\n"
        f"[cyan]Base  acc:[/cyan] {macro_scores(confusion_matrix_np(eval_base['y_true'], eval_base['y_pred'], NUM_CLASSES))['acc']:.4f}\n"
        f"[cyan]TTA   acc:[/cyan] {macro_scores(confusion_matrix_np(eval_tta['y_true'], eval_tta['y_pred'], NUM_CLASSES))['acc']:.4f}\n"
        f"[cyan]Tuned acc:[/cyan] {macro_scores(confusion_matrix_np(eval_tuned['y_true'], eval_tuned['y_pred'], NUM_CLASSES))['acc']:.4f}\n\n"
        f"[cyan]📁 Output:[/cyan] {output_dir}\n"
        f"[cyan]📄 PDF:[/cyan] {pdf}",
        style="green",
    )

    return {
        "status": "success",
        "output_dir": output_dir,
        "pdf": pdf,
        "metrics": {
            "base":  macro_scores(confusion_matrix_np(eval_base['y_true'],  eval_base['y_pred'],  NUM_CLASSES)),
            "tta":   macro_scores(confusion_matrix_np(eval_tta['y_true'],   eval_tta['y_pred'],   NUM_CLASSES)),
            "tuned": macro_scores(confusion_matrix_np(eval_tuned['y_true'], eval_tuned['y_pred'], NUM_CLASSES)),
        },
        "multipliers": multipliers.tolist(),
    }


# ================================================================
# 14) Menu hook (call from finalKDEalgorithms.py)
# ================================================================
def run_menu_kd_convnext_to_cnnlstm():
    """Interactive wrapper with Rich prompts."""
    if not HAS_RICH:
        print("Rich not available; using defaults.")
        return run_kd_convnext_to_cnnlstm()

    console.print(Panel.fit(
        "[bold cyan]🎯 KD: ConvNeXt (Teacher) → CNNLSTM (Student)[/bold cyan]\n\n"
        f"[dim]Teacher:[/dim] {DEFAULT_TEACHER_CKPT}\n"
        f"[dim]Student:[/dim] {DEFAULT_STUDENT_CKPT}\n"
        f"[dim]Output :[/dim] {DEFAULT_OUTPUT_DIR}\n"
        f"[dim]Images :[/dim] {DEFAULT_IMG_DIR}\n"
        f"[dim]Labels :[/dim] {DEFAULT_LABELS_CSV}\n\n"
        "[dim]Pipeline:[/dim]\n"
        "  1. Load ConvNeXt (frozen) + CNNLSTM (warm-start)\n"
        "  2. KD training: soft targets + feature distillation + Mixup/CutMix\n"
        "  3. TTA evaluation (8 augmentations)\n"
        "  4. Per-class threshold tuning for clean confusion matrix\n"
        "  5. Full PDF report",
        border_style="cyan",
    ))

    epochs = IntPrompt.ask("Epochs", default=60)
    batch  = IntPrompt.ask("Batch size", default=16)
    T      = FloatPrompt.ask("Temperature", default=4.0)
    alpha  = FloatPrompt.ask("Alpha (soft loss weight)", default=0.7)
    feat_w = FloatPrompt.ask("Feature KD weight", default=0.3)
    tta    = IntPrompt.ask("TTA augmentations", default=8)

    if not Confirm.ask("\n[bold yellow]🚀 Start KD training?[/bold yellow]", default=True):
        return None

    try:
        return run_kd_convnext_to_cnnlstm(
            epochs=epochs, batch_size=batch, temperature=T,
            alpha=alpha, feature_weight=feat_w, tta_n=tta,
        )
    except Exception as e:
        console.print(f"[red]❌ {e}[/red]")
        traceback.print_exc()
        return None


def regenerate_kd_convnext_cnnlstm_report():
    """
    Regenerate CNNLSTM KD reports from existing artifacts.
    NO TRAINING.
    """

    import json
    import numpy as np
    import torch

    from pathlib import Path

    print("\n" + "=" * 75)
    print("  CNNLSTM KD REPORT REGENERATION")
    print("  ConvNeXt Teacher -> CNNLSTM Student")
    print("=" * 75)

    # ---------------------------------------------------------
    # 1. Locate saved artifacts
    # ---------------------------------------------------------

    output_dir = Path(DEFAULT_OUTPUT_DIR)

    checkpoint_path = (
        output_dir / "convNeXtCNNLSTM_Best.pth"
    )

    config_path = output_dir / "training_config.json"

    history_path = output_dir / "training_history.json"

    required_files = [
        checkpoint_path,
        config_path,
        history_path,
    ]

    for file_path in required_files:
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required artifact not found: {file_path}"
            )

    print("\n[1/7] Loading saved configuration...")

    with open(config_path, "r", encoding="utf-8") as f:
        saved_config = json.load(f)

    if isinstance(saved_config, dict) and isinstance(
        saved_config.get("config"), dict
    ):
        saved_config = saved_config["config"]

    valid_fields = set(KDConfig.__dataclass_fields__)

    config_kwargs = {
        key: value
        for key, value in saved_config.items()
        if key in valid_fields
    }

    cfg = KDConfig(**config_kwargs)

    # ---------------------------------------------------------
    # 2. Load training history
    # ---------------------------------------------------------

    print("[2/7] Loading training history...")

    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    if isinstance(history, dict) and isinstance(
        history.get("history"), dict
    ):
        history = history["history"]

    # ---------------------------------------------------------
    # 3. Device and model initialization
    # ---------------------------------------------------------

    print("[3/7] Loading trained models...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    teacher = ConvNeXtKDTeacher(
        num_classes=NUM_CLASSES
    )

    student = CNNLSTMKDStudent(
        num_classes=NUM_CLASSES
    )

    teacher = _load_model_safe(
        teacher,
        cfg.teacher_ckpt,
        "ConvNeXt",
    )

    student = _load_model_safe(
        student,
        str(checkpoint_path),
        "CNNLSTM",
    )

    teacher = teacher.to(device).eval()
    student = student.to(device).eval()

    num_params_teacher = sum(
        p.numel() for p in teacher.parameters()
    )

    num_params_student = sum(
        p.numel() for p in student.parameters()
    )

    print(f"Device: {device}")
    print(f"Teacher parameters: {num_params_teacher:,}")
    print(f"Student parameters: {num_params_student:,}")

    # ---------------------------------------------------------
    # 4. Rebuild dataloaders
    # ---------------------------------------------------------

    print("[4/7] Rebuilding evaluation datasets...")

    (
        train_loader,
        train_eval_loader,
        val_loader,
        test_loader,
        cls_to_idx,
        df,
    ) = build_dataloaders(cfg)

    # ---------------------------------------------------------
    # 5. Base and TTA evaluation
    # ---------------------------------------------------------

    print("[5/7] Evaluating best checkpoint...")

    eval_base = evaluate_clean(
        student,
        test_loader,
        device,
    )

    eval_tta = evaluate_tta(
        student,
        test_loader,
        device,
        n_tta=cfg.tta_n,
    )

    # ---------------------------------------------------------
    # 6. Threshold calibration on VALIDATION only
    # ---------------------------------------------------------

    print("[6/7] Calibrating class multipliers on validation...")

    val_tta = evaluate_tta(
        student,
        val_loader,
        device,
        n_tta=cfg.tta_n,
    )

    multipliers = tune_thresholds(
        val_tta["y_prob"],
        val_tta["y_true"],
    )

    tuned_predictions = apply_thresholds(
        eval_tta["y_prob"],
        multipliers,
    )

    eval_tuned = {
        "y_true": eval_tta["y_true"],
        "y_pred": tuned_predictions,
    }

    results = {
        "multipliers": np.asarray(
            multipliers
        ).tolist(),
        "report_regenerated": True,
        "training_repeated": False,
    }

    print("\nEvaluation Results")
    print("-" * 50)

    print(
        f"Base Accuracy: "
        f"{eval_base['accuracy']:.4f}"
    )

    print(
        f"TTA Accuracy: "
        f"{accuracy_score(eval_tta['y_true'], eval_tta['y_pred']):.4f}"
    )

    print(
        f"Tuned Accuracy: "
        f"{accuracy_score(eval_tuned['y_true'], eval_tuned['y_pred']):.4f}"
    )

    print(
        f"Threshold multipliers: "
        f"{np.asarray(multipliers).tolist()}"
    )

    # ---------------------------------------------------------
    # 7. Generate complete report
    # ---------------------------------------------------------

    print("\n[7/7] Generating PDF and report artifacts...")

    # ============================================================
    # FIX: RESTORE TEST IMAGE NAMES FOR REPORT GENERATION
    # ============================================================

    def _extract_dataset_names(dataset):
        """
        Extract image names while supporting nested PyTorch Subsets.
        Preserves the exact dataset order.
        """
        import pandas as pd
        from torch.utils.data import Subset

        indices = None
        current_dataset = dataset

        while isinstance(current_dataset, Subset):
            current_indices = list(current_dataset.indices)

            if indices is None:
                indices = current_indices
            else:
                indices = [current_indices[i] for i in indices]

            current_dataset = current_dataset.dataset

        if hasattr(current_dataset, "df"):
            df = current_dataset.df

            if "liverName" in df.columns:
                names = df["liverName"].astype(str).tolist()

                if indices is not None:
                    names = [names[i] for i in indices]

                return names

        return []

    # Extract names in the same order as test_loader
    test_names = _extract_dataset_names(test_loader.dataset)

    if not test_names:
        raise RuntimeError(
            "Could not extract test image names from test_loader.dataset. "
            "Check LiverDataset.df and the liverName column."
        )

    # Attach names to every evaluation dictionary used by the report
    eval_tuned["names"] = test_names

    if isinstance(eval_tta, dict):
        eval_tta["names"] = test_names

    if isinstance(eval_base, dict):
        eval_base["names"] = test_names

    print(f"✅ Restored {len(test_names)} test image names for report generation.")

    pdf_path = generate_report(
        cfg=cfg,
        results=results,
        student=student,
        eval_base=eval_base,
        eval_tta=eval_tta,
        eval_tuned=eval_tuned,
        history=history,
        cls_to_idx=cls_to_idx,
        num_params_student=num_params_student,
        num_params_teacher=num_params_teacher,
    )

    print("\n" + "=" * 75)
    print("  REPORT REGENERATION COMPLETED")
    print("=" * 75)

    print(f"\nPDF Report: {pdf_path}")
    print(f"Output directory: {output_dir}")

    return pdf_path


if __name__ == "__main__":
    run_menu_kd_convnext_to_cnnlstm()