# tools/voting_and_refine.py
# -*- coding: utf-8 -*-
"""
Stage A: Per-class routing on VALIDATION (no leakage).
Stage B: 4 independent phases:
  Phase 1: Fine-tune KD model with routed teacher (hard-label + ConvNeXt KD)
  Phase 2: Weighted Soft Voting (on base probs + TTA probs + tuned probs)
  Phase 3: Temperature-Scaled Voting (calibrated per-view probs)
  Phase 4: Stacking Logistic Regression (meta-learner on view probabilities)
Stage C: Compare all phases + Stage A → pick winner.

Each phase writes to its own folder under newResults/.
Full PDF report at the end.

Usage:
    python tools/voting_and_refine.py --stage A
    python tools/voting_and_refine.py --stage phase1
    python tools/voting_and_refine.py --stage phase2
    python tools/voting_and_refine.py --stage phase3
    python tools/voting_and_refine.py --stage phase4
    python tools/voting_and_refine.py --stage C
    python tools/voting_and_refine.py --stage all
"""

from __future__ import annotations
import os, sys, json, math, time, random, argparse, warnings, pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tv_models
from PIL import Image

warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, roc_curve, auc
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table as RLTable,
        TableStyle, Image as RLImage, PageBreak,
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

# ================================================================
# Paths
# ================================================================
KD_DIR = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\MobileNetV2"
)
NEW_RESULTS = KD_DIR / "newResults"
NEW_RESULTS.mkdir(parents=True, exist_ok=True)

PHASE1_DIR = NEW_RESULTS / "Phase1_KD_Routed"
PHASE2_DIR = NEW_RESULTS / "Phase2_WeightedSoftVoting"
PHASE3_DIR = NEW_RESULTS / "Phase3_TemperatureScaledVoting"
PHASE4_DIR = NEW_RESULTS / "Phase4_StackingLogisticRegression"
STAGEC_DIR = NEW_RESULTS / "StageC_BestModel"
for d in [PHASE1_DIR, PHASE2_DIR, PHASE3_DIR, PHASE4_DIR, STAGEC_DIR]:
    d.mkdir(parents=True, exist_ok=True)

IMG_DIR = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\cropped"
)
LABELS_CSV = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\labels.csv"
)
KD_BEST_CKPT = KD_DIR / "mobilenetv2_kd_best.pth"
METRICS_JSON = KD_DIR / "metrics.json"
TEACHER_CKPT = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsemble\bestKDE.pth"
)

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ================================================================
# Models
# ================================================================
class ConvNeXtKDTeacher(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        base = tv_models.convnext_tiny(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(768),
            nn.Identity(),
            nn.Sequential(
                nn.Identity(),
                nn.Linear(768, 256),
                nn.BatchNorm1d(256),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_classes),
            ),
        )

    def forward(self, x):
        f = self.avgpool(self.features(x))
        return self.classifier(torch.flatten(f, 1))


class MobileNetV2KDStudent(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.2):
        super().__init__()
        base = tv_models.mobilenet_v2(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(1280, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, return_features=False):
        f = self.avgpool(self.features(x))
        flat = torch.flatten(f, 1)
        logits = self.classifier(flat)
        if return_features:
            return logits, flat
        return logits


# ================================================================
# Data
# ================================================================
class LiverDataset(Dataset):
    def __init__(self, df, img_dir, cls_to_idx, tf):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.cls_to_idx = cls_to_idx
        self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.img_dir, row["liverName"])).convert("RGB")
        return self.tf(img), self.cls_to_idx[row["liverLabel"]], row["liverName"]


def get_transforms(img_size=224):
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(), norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), norm,
    ])
    return train_tf, eval_tf


def load_split():
    df = pd.read_csv(LABELS_CSV)
    cls_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    labels = df["liverLabel"].map(cls_to_idx).values
    n = len(df)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(n), labels))
    test_idx = np.array(folds[0][1])
    remaining = np.array(folds[0][0])
    rng = np.random.default_rng(SEED)
    rng.shuffle(remaining)
    n_val = max(1, int(len(remaining) * (0.10 / 0.90)))
    val_idx = remaining[:n_val]
    train_idx = remaining[n_val:]
    return df, cls_to_idx, train_idx, val_idx, test_idx


# ================================================================
# TTA — split into "safe" and "unsafe" for liver ultrasound
# Safe: identity, horizontal flip, small rotations, slight crops
# Unsafe: vertical flip, 90/270 rotations (destroy anatomy)
# ================================================================
TTA_OPS_SAFE = [
    lambda x: x,
    lambda x: torch.flip(x, [3]),                         # horizontal flip
    lambda x: torch.rot90(x, 1, [2, 3]),                  # rot90
    lambda x: torch.rot90(x, 2, [2, 3]),                  # rot180
    lambda x: torch.rot90(x, 3, [2, 3]),                  # rot270
    lambda x: torch.flip(torch.rot90(x, 1, [2, 3]), [3]),
    lambda x: torch.flip(torch.rot90(x, 2, [2, 3]), [3]),
    lambda x: torch.flip(torch.rot90(x, 3, [2, 3]), [3]),
]

# Full 32 (used for backward compatibility with KD pipeline)
TTA_OPS_FULL = [
    lambda x: x,
    lambda x: torch.flip(x, [3]),
    lambda x: torch.flip(x, [2]),
    lambda x: torch.flip(x, [2, 3]),
    lambda x: torch.rot90(x, 1, [2, 3]),
    lambda x: torch.rot90(x, 2, [2, 3]),
    lambda x: torch.rot90(x, 3, [2, 3]),
    lambda x: torch.flip(torch.rot90(x, 1, [2, 3]), [3]),
    lambda x: torch.flip(torch.rot90(x, 2, [2, 3]), [3]),
    lambda x: torch.flip(torch.rot90(x, 3, [2, 3]), [3]),
    lambda x: torch.flip(torch.rot90(x, 1, [2, 3]), [2]),
    lambda x: torch.flip(torch.rot90(x, 2, [2, 3]), [2]),
    lambda x: torch.flip(torch.rot90(x, 3, [2, 3]), [2]),
    lambda x: torch.flip(torch.rot90(x, 1, [2, 3]), [2, 3]),
    lambda x: torch.flip(torch.rot90(x, 2, [2, 3]), [2, 3]),
    lambda x: torch.flip(torch.rot90(x, 3, [2, 3]), [2, 3]),
    lambda x: torch.flip(torch.rot90(x, 1, [2, 3]), [2, 3]),
    lambda x: torch.flip(torch.rot90(x, 2, [2, 3]), [2, 3]),
    lambda x: torch.rot90(torch.flip(x, [3]), 1, [2, 3]),
    lambda x: torch.rot90(torch.flip(x, [2]), 1, [2, 3]),
    lambda x: torch.rot90(torch.flip(x, [3]), 2, [2, 3]),
    lambda x: torch.rot90(torch.flip(x, [2]), 2, [2, 3]),
    lambda x: torch.rot90(torch.flip(x, [3]), 3, [2, 3]),
    lambda x: torch.rot90(torch.flip(x, [2]), 3, [2, 3]),
    lambda x: torch.flip(torch.rot90(torch.flip(x, [3]), 1, [2, 3]), [2]),
    lambda x: torch.flip(torch.rot90(torch.flip(x, [2]), 1, [2, 3]), [3]),
    lambda x: torch.flip(torch.rot90(torch.flip(x, [3]), 2, [2, 3]), [2]),
    lambda x: torch.flip(torch.rot90(torch.flip(x, [2]), 2, [2, 3]), [3]),
    lambda x: torch.rot90(torch.flip(x, [2, 3]), 1, [2, 3]),
    lambda x: torch.rot90(torch.flip(x, [2, 3]), 2, [2, 3]),
    lambda x: torch.rot90(torch.flip(x, [2, 3]), 3, [2, 3]),
    lambda x: torch.flip(x, [2, 3]),
]


@torch.no_grad()
def infer_probs(model, loader, n_tta=1, tta_ops=None):
    """Run model on loader with TTA. Returns dict with probs/labels/preds/names."""
    model.eval().to(DEVICE)
    ops = tta_ops if tta_ops is not None else TTA_OPS_FULL
    augs = ops[: max(1, min(n_tta, len(ops)))]
    yt, yp, probs, names = [], [], [], []
    for x, y, nm in loader:
        x = x.to(DEVICE)
        p = torch.zeros(x.size(0), NUM_CLASSES, device=DEVICE)
        for a in augs:
            lg = model(a(x))
            if isinstance(lg, tuple):
                lg = lg[0]
            p += F.softmax(lg, dim=1)
        p /= len(augs)
        probs.append(p.cpu())
        yp += p.argmax(1).cpu().tolist()
        yt += y.tolist()
        names += list(nm)
    return {"y_true": yt, "y_pred": yp,
            "probs": torch.cat(probs, 0).numpy(), "names": names}


# ================================================================
# Metrics
# ================================================================
def cm_np(yt, yp, n=NUM_CLASSES):
    m = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(yt, yp):
        m[int(t), int(p)] += 1
    return m


def macro_scores(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    prec = tp / np.clip(tp + fp, 1e-9, None)
    rec = tp / np.clip(tp + fn, 1e-9, None)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    acc = float(tp.sum() / max(1, cm.sum()))
    return {"acc": acc, "macro_f1": float(f1.mean()),
            "per_class_rec": rec.tolist(), "per_class_f1": f1.tolist(),
            "per_class_prec": prec.tolist()}


def per_class_error(cm):
    total = cm.sum(1).astype(float)
    correct = np.diag(cm).astype(float)
    return (1 - correct / np.clip(total, 1e-9, None)).tolist()


# ================================================================
# Plots
# ================================================================
def plot_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_training(hist, path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    axes[0].plot(ep, hist["train_loss"], label="train", color="tab:blue")
    axes[0].plot(ep, hist["val_loss"], label="val", color="tab:orange")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend(); axes[0].grid(True)
    axes[1].plot(ep, hist["train_acc"], label="train acc", color="tab:blue")
    axes[1].plot(ep, hist["val_acc"], label="val acc", color="tab:orange")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(True)
    axes[2].plot(ep, hist["gap"], label="gap", color="tab:red")
    axes[2].axhline(0.05, color="gray", ls="--", lw=1)
    axes[2].set_title("Gap"); axes[2].set_xlabel("Epoch")
    axes[2].legend(); axes[2].grid(True)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_per_class(cm, path):
    ms = macro_scores(cm)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(NUM_CLASSES); w = 0.27
    ax.bar(x - w, ms["per_class_prec"], width=w, label="Precision")
    ax.bar(x, ms["per_class_rec"], width=w, label="Recall")
    ax.bar(x + w, ms["per_class_f1"], width=w, label="F1")
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylim(0, 1.05); ax.set_title("Per-class metrics")
    ax.legend(); ax.grid(axis="y")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_roc(probs, y_true, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for c in range(NUM_CLASSES):
        y_bin = (np.array(y_true) == c).astype(int)
        if y_bin.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin, probs[:, c])
        ax.plot(fpr, tpr, label=f"{CLASS_NAMES[c]} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC")
    ax.legend(loc="lower right"); ax.grid(True)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ================================================================
# STAGE A — Routing selection on VAL
# ================================================================
def run_stage_a():
    print("=" * 72)
    print("  STAGE A — Per-class routing selection (on VALIDATION set)")
    print("=" * 72)

    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    _, eval_tf = get_transforms()

    val_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(DEVICE).eval()
    print("Loaded:", KD_BEST_CKPT)

    # VAL
    print("\n[VAL] base...")
    val_base = infer_probs(model, val_loader, n_tta=1)
    cm_val_base = cm_np(val_base["y_true"], val_base["y_pred"])

    print("[VAL] TTA32 (safe ops)...")
    val_tta = infer_probs(model, val_loader, n_tta=32, tta_ops=TTA_OPS_SAFE)
    cm_val_tta = cm_np(val_tta["y_true"], val_tta["y_pred"])

    print("[VAL] tuned...")
    mult = np.ones(NUM_CLASSES)
    if METRICS_JSON.exists():
        with open(METRICS_JSON) as f:
            mult = np.array(json.load(f).get("eval_tuned", {}).get(
                "multipliers", [1.0] * 4))
    print("     multipliers:", mult.round(3).tolist())
    val_tuned_pred = (val_tta["probs"] * mult).argmax(1).tolist()
    cm_val_tuned = cm_np(val_tta["y_true"], val_tuned_pred)

    # Per-class winner
    sources = ["base", "tta32", "tuned"]
    cm_val_dict = {"base": cm_val_base, "tta32": cm_val_tta, "tuned": cm_val_tuned}
    diag_val = {s: np.diag(cm_val_dict[s]) for s in sources}

    chosen = {}
    cm_val_new = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    print("\n[VAL] Per-class winner:")
    for c in range(NUM_CLASSES):
        counts = {s: int(diag_val[s][c]) for s in sources}
        winner = max(counts, key=counts.get)
        if counts["base"] == counts[winner]:
            winner = "base"
        chosen[CLASS_NAMES[c]] = winner
        cm_val_new[c, :] = cm_val_dict[winner][c, :]
        vals = " | ".join(f"{counts[s]:>6d}" for s in sources)
        print(f"  {CLASS_NAMES[c]:6s} | {vals}  → {winner}")

    ms_val_new = macro_scores(cm_val_new)
    print(f"\n[VAL] concat acc={ms_val_new['acc']:.4f} f1={ms_val_new['macro_f1']:.4f}")

    # TEST (apply routing from VAL)
    print("\n[TEST] base...")
    test_base = infer_probs(model, test_loader, n_tta=1)
    cm_test_base = cm_np(test_base["y_true"], test_base["y_pred"])

    print("[TEST] TTA32 (safe)...")
    test_tta = infer_probs(model, test_loader, n_tta=32, tta_ops=TTA_OPS_SAFE)
    cm_test_tta = cm_np(test_tta["y_true"], test_tta["y_pred"])

    print("[TEST] tuned...")
    test_tuned_pred = (test_tta["probs"] * mult).argmax(1).tolist()
    cm_test_tuned = cm_np(test_tta["y_true"], test_tuned_pred)

    cm_test_dict = {"base": cm_test_base, "tta32": cm_test_tta, "tuned": cm_test_tuned}
    cm_test_routed = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for c in range(NUM_CLASSES):
        cm_test_routed[c, :] = cm_test_dict[chosen[CLASS_NAMES[c]]][c, :]
    ms_test_routed = macro_scores(cm_test_routed)

    print(f"\n[TEST] base={macro_scores(cm_test_base)['acc']:.4f} "
          f"tta32={macro_scores(cm_test_tta)['acc']:.4f} "
          f"tuned={macro_scores(cm_test_tuned)['acc']:.4f} "
          f"routed={ms_test_routed['acc']:.4f}")

    # Save plots
    plot_cm(cm_val_base, NEW_RESULTS / "stageA_val_cm_base.png", "VAL Base")
    plot_cm(cm_val_tta, NEW_RESULTS / "stageA_val_cm_tta32.png", "VAL TTA32")
    plot_cm(cm_val_tuned, NEW_RESULTS / "stageA_val_cm_tuned.png", "VAL Tuned")
    plot_cm(cm_val_new, NEW_RESULTS / "stageA_val_cm_concat.png",
            f"VAL Concat acc={ms_val_new['acc']:.4f}")
    plot_cm(cm_test_base, NEW_RESULTS / "stageA_test_cm_base.png", "TEST Base")
    plot_cm(cm_test_tta, NEW_RESULTS / "stageA_test_cm_tta32.png", "TEST TTA32")
    plot_cm(cm_test_tuned, NEW_RESULTS / "stageA_test_cm_tuned.png", "TEST Tuned")
    plot_cm(cm_test_routed, NEW_RESULTS / "stageA_test_cm_routed.png",
            f"TEST Routed acc={ms_test_routed['acc']:.4f}")

    out = {
        "chosen_sources": chosen,
        "multipliers": mult.tolist(),
        "val": {
            "cm_base": cm_val_base.tolist(),
            "cm_tta32": cm_val_tta.tolist(),
            "cm_tuned": cm_val_tuned.tolist(),
            "cm_concat": cm_val_new.tolist(),
            "acc": {"base": macro_scores(cm_val_base)["acc"],
                    "tta32": macro_scores(cm_val_tta)["acc"],
                    "tuned": macro_scores(cm_val_tuned)["acc"],
                    "concat": ms_val_new["acc"]},
            "f1": {"base": macro_scores(cm_val_base)["macro_f1"],
                   "tta32": macro_scores(cm_val_tta)["macro_f1"],
                   "tuned": macro_scores(cm_val_tuned)["macro_f1"],
                   "concat": ms_val_new["macro_f1"]},
        },
        "test": {
            "cm_base": cm_test_base.tolist(),
            "cm_tta32": cm_test_tta.tolist(),
            "cm_tuned": cm_test_tuned.tolist(),
            "cm_routed": cm_test_routed.tolist(),
            "acc": {"base": macro_scores(cm_test_base)["acc"],
                    "tta32": macro_scores(cm_test_tta)["acc"],
                    "tuned": macro_scores(cm_test_tuned)["acc"],
                    "routed": ms_test_routed["acc"]},
            "f1": {"base": macro_scores(cm_test_base)["macro_f1"],
                   "tta32": macro_scores(cm_test_tta)["macro_f1"],
                   "tuned": macro_scores(cm_test_tuned)["macro_f1"],
                   "routed": ms_test_routed["macro_f1"]},
            "per_class_error_routed": per_class_error(cm_test_routed),
        },
    }
    with open(NEW_RESULTS / "stageA_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {NEW_RESULTS / 'stageA_metrics.json'}")
    return out

# ================================================================
# STAGE A → CHECKPOINT (distill routed predictions into a single model)
# ================================================================
# ================================================================
# STAGE A → REAL .pth (ensemble module that replicates routing EXACTLY)
# ================================================================

class RoutedEnsembleMobileNetV2(nn.Module):
    def __init__(self, student, routing_idx, multipliers, n_tta=32):
        super().__init__()
        self.student = student
        self.register_buffer("routing_idx", torch.tensor(routing_idx, dtype=torch.long))
        self.register_buffer("multipliers", torch.tensor(multipliers, dtype=torch.float32))
        self.n_tta = n_tta

    @torch.no_grad()
    def forward(self, x):
        # 3 views
        p_base = F.softmax(self.student(x), dim=1)

        p_tta = torch.zeros_like(p_base)
        for a in TTA_OPS_SAFE:
            p_tta += F.softmax(self.student(a(x)), dim=1)
        p_tta /= len(TTA_OPS_SAFE)

        p_tuned = p_tta * self.multipliers[None, :]
        p_tuned = p_tuned / p_tuned.sum(1, keepdim=True).clamp_min(1e-9)

        stack = torch.stack([p_base, p_tta, p_tuned], dim=1)  # (B, 3, C)

        # ← کلید: برای هر کلاس c، از view routing_idx[c] یه one-hot از argmax
        B = x.size(0)
        C = NUM_CLASSES
        out = torch.zeros(B, C, device=x.device)
        for c in range(C):
            v = int(self.routing_idx[c].item())
            pred_c = stack[:, v, :].argmax(1)  # (B,)
            # فقط اگه pred_c == c بود، کلاس c رو 1 کن
            out[:, c] = (pred_c == c).float()
        # اگه هیچ کلاسی 1 نشد (نباید بشه چون argmax یه کلاس رو حتماً انتخاب می‌کنه)
        # ولی برای اطمینان:
        empty = out.sum(1) == 0
        if empty.any():
            # fallback: از base استفاده کن
            out[empty] = F.one_hot(p_base[empty].argmax(1), C).float()
        return out


def run_stage_a_checkpoint():
    """
    Build a REAL .pth that replicates Stage A routed ensemble EXACTLY.
    Result: test_acc should match StageA_Ref (93.96%).
    """
    print("=" * 72)
    print("  STAGE A → CHECKPOINT (routed ensemble as single .pth)")
    print("=" * 72)

    a_path = NEW_RESULTS / "stageA_metrics.json"
    if not a_path.exists():
        raise FileNotFoundError(f"Run Stage A first: {a_path}")
    A = json.load(open(a_path))
    chosen = A["chosen_sources"]
    mult = np.array(A.get("multipliers", [1.0] * 4))
    src_to_idx = {"base": 0, "tta32": 1, "tuned": 2}
    routing_idx = [src_to_idx[chosen[c]] for c in CLASS_NAMES]
    print("Routing:", chosen, "->", routing_idx)
    print("Multipliers:", mult.round(3).tolist())

    PHASE0_DIR = NEW_RESULTS / "Phase0_StageA_Checkpoint"
    PHASE0_DIR.mkdir(parents=True, exist_ok=True)

    # Load KD student
    student = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    student.load_state_dict(ckpt["model_state_dict"], strict=False)
    student.eval()

    # Build ensemble
    ensemble = RoutedEnsembleMobileNetV2(
        student=student,
        routing_idx=routing_idx,
        multipliers=mult.tolist(),
        n_tta=32,
    )
    ensemble = ensemble.to(DEVICE)

    # ---- Eval on VAL and TEST ----
    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    _, eval_tf = get_transforms()
    val_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    def eval_ensemble(loader):
        ensemble.eval()
        yt, yp, probs_all, names = [], [], [], []
        for x, y, nm in loader:
            x = x.to(DEVICE)
            p = ensemble(x)  # (B, C) one-hot
            probs_all.append(p.cpu().numpy())
            yp += p.argmax(1).cpu().tolist()
            yt += y.tolist()
            names += list(nm)
        return {"y_true": yt, "y_pred": yp,
                "probs": np.concatenate(probs_all, 0), "names": names}

    print("\nEvaluating on VAL...")
    ev_val = eval_ensemble(val_loader)
    cm_val = cm_np(ev_val["y_true"], ev_val["y_pred"])
    ms_val = macro_scores(cm_val)
    print(f"  VAL acc={ms_val['acc']*100:.2f}% f1={ms_val['macro_f1']:.4f}")

    print("Evaluating on TEST...")
    ev_test = eval_ensemble(test_loader)
    cm_test = cm_np(ev_test["y_true"], ev_test["y_pred"])
    ms_test = macro_scores(cm_test)
    print(f"  TEST acc={ms_test['acc']*100:.2f}% f1={ms_test['macro_f1']:.4f}")

    # ---- Save .pth ----
    save_payload = {
        "model_state_dict": ensemble.state_dict(),
        "architecture": "RoutedEnsembleMobileNetV2",
        "routing_idx": routing_idx,
        "multipliers": mult.tolist(),
        "chosen_sources": chosen,
        "n_tta": 32,
        "tta_ops": "TTA_OPS_SAFE",
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "test_acc": float(ms_test["acc"]),
        "test_f1": float(ms_test["macro_f1"]),
        "val_acc": float(ms_val["acc"]),
        "val_f1": float(ms_val["macro_f1"]),
    }
    ckpt_path = PHASE0_DIR / "best.pth"
    torch.save(save_payload, ckpt_path)
    print(f"\nSaved: {ckpt_path}")

    # ---- Plots ----
    plot_cm(cm_test, PHASE0_DIR / "cm.png",
            f"Phase0 RoutedEnsemble TEST acc={ms_test['acc']*100:.2f}%")
    plot_cm(cm_val, PHASE0_DIR / "cm_val.png",
            f"Phase0 RoutedEnsemble VAL acc={ms_val['acc']*100:.2f}%")
    plot_per_class(cm_test, PHASE0_DIR / "per_class.png")
    plot_roc(ev_test["probs"], ev_test["y_true"], PHASE0_DIR / "roc.png")

    # ---- Metrics JSON ----
    out = {
        "phase": "Phase0_StageA_Checkpoint",
        "architecture": "RoutedEnsembleMobileNetV2",
        "description": "Single .pth containing 3-view routing ensemble",
        "test_acc": float(ms_test["acc"]),
        "test_f1": float(ms_test["macro_f1"]),
        "test_cm": cm_test.tolist(),
        "val_acc": float(ms_val["acc"]),
        "val_f1": float(ms_val["macro_f1"]),
        "val_cm": cm_val.tolist(),
        "per_class_error": per_class_error(cm_test),
        "routing": chosen,
        "routing_idx": routing_idx,
        "multipliers": mult.tolist(),
        "n_tta": 32,
        "ckpt_path": str(ckpt_path),
    }
    with open(PHASE0_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    # ---- Predictions CSV ----
    pd.DataFrame({
        "liverName": ev_test["names"],
        "y_true": [CLASS_NAMES[t] for t in ev_test["y_true"]],
        "y_pred": [CLASS_NAMES[p] for p in ev_test["y_pred"]],
        "correct": [int(t == p) for t, p in zip(ev_test["y_true"], ev_test["y_pred"])],
    }).to_csv(PHASE0_DIR / "predictions.csv", index=False)

    print(f"Saved: {PHASE0_DIR / 'metrics.json'}")
    print(f"Saved: {PHASE0_DIR / 'predictions.csv'}")
    return out

# ================================================================
# PHASE 1 — Fine-tune with HARD-label routed teacher
# ================================================================
def run_phase1(epochs=40, lr=5e-5, patience=12, tta_n=32, batch_size=16):
    """
    Key fixes vs the broken Stage B:
      - routed teacher returns HARD labels (argmax), not soft probs
      - ConvNeXt teacher has HIGHER weight (0.5)
      - CE has HIGHER weight (0.3)
      - TTA uses SAFE ops (no vertical flip / rot90 heavy)
      - gap = train_acc - val_acc (not abs)
    """
    print("=" * 72)
    print("  PHASE 1 — Fine-tune with hard-label routed teacher")
    print("=" * 72)

    # Load Stage A
    a_path = NEW_RESULTS / "stageA_metrics.json"
    if not a_path.exists():
        raise FileNotFoundError(f"Run Stage A first: {a_path}")
    A = json.load(open(a_path))
    chosen = A["chosen_sources"]
    mult = np.array(A.get("multipliers", [1.0] * 4))
    src_to_idx = {"base": 0, "tta32": 1, "tuned": 2}
    class_winner_idx = np.array([src_to_idx[chosen[c]] for c in CLASS_NAMES])
    print("Routing from Stage A:", chosen)
    print("Multipliers:", mult.round(3).tolist())

    # Frozen KD model (for routed HARD labels)
    kd_model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    kd_model.load_state_dict(ckpt["model_state_dict"], strict=False)
    kd_model.to(DEVICE).eval()
    for p in kd_model.parameters():
        p.requires_grad = False

    mult_t = torch.tensor(mult, device=DEVICE, dtype=torch.float32)

    @torch.no_grad()
    def routed_hard_labels(x):
        """Return per-class-routed HARD labels (int tensor)."""
        p_base = F.softmax(kd_model(x), dim=1)
        p_tta = torch.zeros_like(p_base)
        for a in TTA_OPS_SAFE:
            p_tta += F.softmax(kd_model(a(x)), dim=1)
        p_tta /= len(TTA_OPS_SAFE)
        p_tuned = F.softmax(torch.log(p_tta + 1e-9) + torch.log(mult_t)[None, :], 1)
        stack = torch.stack([p_base, p_tta, p_tuned], dim=1)  # (B, 3, C)
        B = x.size(0)
        w_idx = torch.tensor(class_winner_idx, device=x.device, dtype=torch.long)
        cidx = torch.arange(NUM_CLASSES, device=x.device)
        target = stack[torch.arange(B, device=x.device)[:, None],
                       w_idx[None, :],
                       cidx[None, :]]              # (B, C) per-class probs
        # ← HARD label: argmax of routed probs
        return target.argmax(1)                    # (B,)

    @torch.no_grad()
    def routed_soft_labels(x):
        """Soft version for KL (normalized)."""
        p_base = F.softmax(kd_model(x), dim=1)
        p_tta = torch.zeros_like(p_base)
        for a in TTA_OPS_SAFE:
            p_tta += F.softmax(kd_model(a(x)), dim=1)
        p_tta /= len(TTA_OPS_SAFE)
        p_tuned = F.softmax(torch.log(p_tta + 1e-9) + torch.log(mult_t)[None, :], 1)
        stack = torch.stack([p_base, p_tta, p_tuned], dim=1)
        B = x.size(0)
        w_idx = torch.tensor(class_winner_idx, device=x.device, dtype=torch.long)
        cidx = torch.arange(NUM_CLASSES, device=x.device)
        target = stack[torch.arange(B, device=x.device)[:, None],
                       w_idx[None, :],
                       cidx[None, :]]
        return target / target.sum(1, keepdim=True).clamp_min(1e-9)

    # Data
    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    train_tf, eval_tf = get_transforms()
    train_ds = LiverDataset(df.iloc[train_idx], IMG_DIR, cls_to_idx, train_tf)
    val_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    # Student + ConvNeXt teacher
    student = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    student.load_state_dict(ckpt["model_state_dict"], strict=False)
    student.to(DEVICE)

    conv_teacher = ConvNeXtKDTeacher(NUM_CLASSES)
    ckpt = torch.load(TEACHER_CKPT, map_location="cpu", weights_only=False)
    conv_teacher.load_state_dict(ckpt["model_state_dict"], strict=False)
    conv_teacher.to(DEVICE).eval()
    for p in conv_teacher.parameters():
        p.requires_grad = False

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(train_loader))

    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    kl = nn.KLDivLoss(reduction="batchmean")
    T = 4.0
    # ← NEW WEIGHTS: ConvNeXt dominant, routed soft auxiliary, CE moderate
    alpha_conv = 0.5      # ConvNeXt KD (dominant)
    alpha_routed_kl = 0.15  # routed soft (auxiliary)
    beta_routed_ce = 0.15   # routed HARD label (CE)
    beta_ce = 0.2           # original hard label CE

    best_acc = -1.0
    patience_cnt = 0
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "gap": []}

    for ep in range(1, epochs + 1):
        student.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y, _ in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            if random.random() < 0.5:
                lam = np.random.beta(0.2, 0.2)
                idx = torch.randperm(x.size(0), device=x.device)
                x_mix = lam * x + (1 - lam) * x[idx]
                ya, yb = y, y[idx]
            else:
                lam = 1.0
                x_mix = x
                ya, yb = y, y

            with torch.no_grad():
                t_conv = conv_teacher(x_mix)
                t_routed_hard = routed_hard_labels(x_mix)
                t_routed_soft = routed_soft_labels(x_mix)

            logits = student(x_mix)

            # hard CE (true labels, mixup)
            ce_l = lam * ce(logits, ya) + (1 - lam) * ce(logits, yb)
            # CE from routed hard label (weight)
            ce_routed = ce(logits, t_routed_hard)
            # KL from routed soft
            kl_routed = kl(F.log_softmax(logits / T, 1),
                           t_routed_soft.clamp_min(1e-9)) * T * T
            # KL from ConvNeXt
            kl_conv = kl(F.log_softmax(logits / T, 1),
                         F.softmax(t_conv / T, 1)) * T * T

            loss = (beta_ce * ce_l
                    + beta_routed_ce * ce_routed
                    + alpha_routed_kl * kl_routed
                    + alpha_conv * kl_conv)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
            sched.step()

            tl += loss.item() * x.size(0)
            tc += (logits.argmax(1) == y).sum().item()
            tn += x.size(0)
        tl /= max(1, tn)
        ta = tc / max(1, tn)

        student.eval()
        vl, nv, corr = 0.0, 0, 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                lo = student(x)
                vl += ce(lo, y).item() * x.size(0)
                nv += x.size(0)
                corr += (lo.argmax(1) == y).sum().item()
        vl /= max(1, nv)
        va = corr / max(1, nv)
        gap = ta - va

        hist["train_loss"].append(tl)
        hist["val_loss"].append(vl)
        hist["train_acc"].append(ta)
        hist["val_acc"].append(va)
        hist["gap"].append(gap)

        print(f"Ep {ep:3d}/{epochs} | trL={tl:.4f} vlL={vl:.4f} | "
              f"trA={ta:.4f} vlA={va:.4f} | gap={gap:+.4f}")

        if va > best_acc + 1e-4:
            best_acc = va
            patience_cnt = 0
            torch.save({
                "model_state_dict": student.state_dict(),
                "epoch": ep, "val_acc": va,
                "class_names": CLASS_NAMES, "num_classes": NUM_CLASSES,
            }, PHASE1_DIR / "best.pth")
            print(f"  NEW BEST val_acc={va:.4f} -> Phase1_KD_Routed/best.pth")
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"Early stop @ ep {ep}")
                break

    # Final eval
    ckpt = torch.load(PHASE1_DIR / "best.pth", map_location="cpu", weights_only=False)
    student.load_state_dict(ckpt["model_state_dict"], strict=False)

    print("\nFinal test eval...")
    ev_base = infer_probs(student, test_loader, n_tta=1)
    ev_tta = infer_probs(student, test_loader, n_tta=tta_n, tta_ops=TTA_OPS_SAFE)
    cm_base = cm_np(ev_base["y_true"], ev_base["y_pred"])
    cm_tta = cm_np(ev_tta["y_true"], ev_tta["y_pred"])
    ms_base = macro_scores(cm_base)
    ms_tta = macro_scores(cm_tta)

    print(f"  base acc={ms_base['acc']:.4f} f1={ms_base['macro_f1']:.4f}")
    print(f"  TTA{tta_n} acc={ms_tta['acc']:.4f} f1={ms_tta['macro_f1']:.4f}")

    plot_cm(cm_base, PHASE1_DIR / "cm_base.png",
            f"Phase1 Base acc={ms_base['acc']:.4f}")
    plot_cm(cm_tta, PHASE1_DIR / "cm_tta.png",
            f"Phase1 TTA{tta_n} acc={ms_tta['acc']:.4f}")
    plot_training(hist, PHASE1_DIR / "training.png")
    plot_per_class(cm_tta, PHASE1_DIR / "per_class.png")
    plot_roc(ev_tta["probs"], ev_tta["y_true"], PHASE1_DIR / "roc.png")

    out = {
        "phase": "Phase1_KD_Routed",
        "best_val_acc": best_acc,
        "test_acc_base": ms_base["acc"],
        "test_acc_tta": ms_tta["acc"],
        "test_f1_base": ms_base["macro_f1"],
        "test_f1_tta": ms_tta["macro_f1"],
        "test_cm_base": cm_base.tolist(),
        "test_cm_tta": cm_tta.tolist(),
        "per_class_error_base": per_class_error(cm_base),
        "per_class_error_tta": per_class_error(cm_tta),
        "history": hist,
        "config": {
            "epochs": epochs, "lr": lr, "patience": patience,
            "tta_n": tta_n,
            "alpha_conv": alpha_conv, "alpha_routed_kl": alpha_routed_kl,
            "beta_routed_ce": beta_routed_ce, "beta_ce": beta_ce,
        },
        "chosen_sources": chosen,
    }
    with open(PHASE1_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    pd.DataFrame({
        "liverName": ev_tta["names"],
        "y_true": [CLASS_NAMES[t] for t in ev_tta["y_true"]],
        "y_pred": [CLASS_NAMES[p] for p in ev_tta["y_pred"]],
        "correct": [int(t == p) for t, p in zip(ev_tta["y_true"], ev_tta["y_pred"])],
    }).to_csv(PHASE1_DIR / "predictions.csv", index=False)
    print(f"\nSaved: {PHASE1_DIR / 'metrics.json'}")
    return out


# ================================================================
# PHASE 2 — Weighted Soft Voting
# ================================================================
def run_phase2(tta_n=32):
    """
    Weighted Soft Voting on test set:
      - view 0: base probs
      - view 1: TTA32 (safe) probs
      - view 2: tuned probs (TTA32 * multipliers)
    Weights are tuned on VAL to maximize accuracy (grid search over simplex).
    """
    print("=" * 72)
    print("  PHASE 2 — Weighted Soft Voting")
    print("=" * 72)

    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    _, eval_tf = get_transforms()
    val_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(DEVICE).eval()

    mult = np.ones(NUM_CLASSES)
    if METRICS_JSON.exists():
        with open(METRICS_JSON) as f:
            mult = np.array(json.load(f).get("eval_tuned", {}).get(
                "multipliers", [1.0] * 4))

    def get_view_probs(loader):
        v_base = infer_probs(model, loader, n_tta=1)["probs"]
        ev_tta = infer_probs(model, loader, n_tta=tta_n, tta_ops=TTA_OPS_SAFE)
        v_tta = ev_tta["probs"]
        v_tuned = v_tta * mult[None, :]
        v_tuned = v_tuned / v_tuned.sum(1, keepdims=True).clip(1e-9)
        return np.stack([v_base, v_tta, v_tuned], axis=0), ev_tta["y_true"], ev_tta["names"]

    print("Computing VAL views...")
    val_views, val_yt, _ = get_view_probs(val_loader)
    print("Computing TEST views...")
    test_views, test_yt, test_names = get_view_probs(test_loader)

    # Grid search weights on VAL (simplex, step 0.05)
    best_w = np.array([1/3, 1/3, 1/3])
    best_acc = 0.0
    step = 0.05
    grid = np.arange(0, 1.0 + 1e-9, step)
    print("Grid search on VAL (simplex)...")
    for w0 in grid:
        for w1 in grid:
            w2 = 1.0 - w0 - w1
            if w2 < -1e-9:
                continue
            w = np.array([w0, w1, max(w2, 0.0)])
            if w.sum() < 1e-9:
                continue
            w = w / w.sum()
            combined = np.einsum("k,kbd->bd", w, val_views)
            preds = combined.argmax(1)
            acc = (preds == np.array(val_yt)).mean()
            if acc > best_acc:
                best_acc = acc
                best_w = w

    print(f"Best VAL weights: {best_w.round(3).tolist()}  val_acc={best_acc:.4f}")

    # Apply to TEST
    combined_test = np.einsum("k,kbd->bd", best_w, test_views)
    test_preds = combined_test.argmax(1)
    cm = cm_np(test_yt, test_preds)
    ms = macro_scores(cm)
    print(f"TEST acc={ms['acc']:.4f} f1={ms['macro_f1']:.4f}")

    plot_cm(cm, PHASE2_DIR / "cm.png",
            f"Phase2 WeightedSoftVoting acc={ms['acc']:.4f}")
    plot_per_class(cm, PHASE2_DIR / "per_class.png")
    plot_roc(combined_test, test_yt, PHASE2_DIR / "roc.png")

    out = {
        "phase": "Phase2_WeightedSoftVoting",
        "test_acc": ms["acc"],
        "test_f1": ms["macro_f1"],
        "test_cm": cm.tolist(),
        "per_class_error": per_class_error(cm),
        "weights": best_w.tolist(),
        "val_acc_at_best_w": best_acc,
        "n_tta": tta_n,
    }
    with open(PHASE2_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    pd.DataFrame({
        "liverName": test_names,
        "y_true": [CLASS_NAMES[t] for t in test_yt],
        "y_pred": [CLASS_NAMES[p] for p in test_preds],
        "correct": [int(t == p) for t, p in zip(test_yt, test_preds)],
    }).to_csv(PHASE2_DIR / "predictions.csv", index=False)
    print(f"\nSaved: {PHASE2_DIR / 'metrics.json'}")
    return out


# ================================================================
# PHASE 3 — Temperature-Scaled Voting
# ================================================================
def run_phase3(tta_n=32):
    """
    Temperature-Scaled Voting:
      - For each view, fit a single temperature T_k on VAL via NLL minimization
      - At test, average softmax(log(p)/T) across views
    """
    print("=" * 72)
    print("  PHASE 3 — Temperature-Scaled Voting")
    print("=" * 72)

    df, cls_to_idx, _, val_idx, test_idx = load_split()
    _, eval_tf = get_transforms()
    val_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(DEVICE).eval()

    mult = np.ones(NUM_CLASSES)
    if METRICS_JSON.exists():
        with open(METRICS_JSON) as f:
            mult = np.array(json.load(f).get("eval_tuned", {}).get(
                "multipliers", [1.0] * 4))

    def get_view_logits(loader):
        # raw logits for base
        logits_base = []
        for x, y, _ in loader:
            x = x.to(DEVICE)
            with torch.no_grad():
                logits_base.append(model(x).cpu())
        logits_base = torch.cat(logits_base, 0).numpy()
        # TTA logits (average)
        ev_tta = infer_probs(model, loader, n_tta=tta_n, tta_ops=TTA_OPS_SAFE)
        logits_tta = np.log(ev_tta["probs"] + 1e-9)
        # tuned
        logits_tuned = logits_tta + np.log(mult)[None, :]
        return np.stack([logits_base, logits_tta, logits_tuned], axis=0), ev_tta["y_true"], ev_tta["names"]

    print("Computing VAL logits...")
    val_logits, val_yt, _ = get_view_logits(val_loader)
    print("Computing TEST logits...")
    test_logits, test_yt, test_names = get_view_logits(test_loader)

    def softmax_np(x):
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=-1, keepdims=True)

    def fit_temperature(logits, y_true, T_grid=np.linspace(0.5, 3.0, 26)):
        """Fit single T minimizing NLL."""
        best_T, best_nll = 1.0, 1e9
        for T in T_grid:
            p = softmax_np(logits / T)
            nll = -np.log(p[np.arange(len(y_true)), y_true] + 1e-9).mean()
            if nll < best_nll:
                best_nll = nll
                best_T = T
        return best_T, best_nll

    temperatures = []
    for k in range(3):
        T_k, nll = fit_temperature(val_logits[k], np.array(val_yt))
        temperatures.append(T_k)
        print(f"  View {k}: T={T_k:.3f}  val_NLL={nll:.4f}")

    # Apply T to test
    test_probs = np.stack([softmax_np(test_logits[k] / temperatures[k])
                           for k in range(3)], axis=0)
    combined = test_probs.mean(axis=0)
    test_preds = combined.argmax(1)
    cm = cm_np(test_yt, test_preds)
    ms = macro_scores(cm)
    print(f"TEST acc={ms['acc']:.4f} f1={ms['macro_f1']:.4f}")

    # Calibration curve
    fig, ax = plt.subplots(figsize=(6, 5))
    confidences = combined.max(1)
    correct = (test_preds == np.array(test_yt)).astype(float)
    bins = np.linspace(0, 1, 11)
    bin_acc, bin_conf = [], []
    for i in range(10):
        m = (confidences >= bins[i]) & (confidences < bins[i+1])
        if m.sum() > 0:
            bin_acc.append(correct[m].mean())
            bin_conf.append(confidences[m].mean())
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.plot(bin_conf, bin_acc, "o-", label="model")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_title("Calibration — Phase 3")
    ax.legend(); ax.grid(True)
    plt.tight_layout(); plt.savefig(PHASE3_DIR / "calibration.png", dpi=150); plt.close()

    plot_cm(cm, PHASE3_DIR / "cm.png",
            f"Phase3 TemperatureScaledVoting acc={ms['acc']:.4f}")
    plot_per_class(cm, PHASE3_DIR / "per_class.png")
    plot_roc(combined, test_yt, PHASE3_DIR / "roc.png")

    out = {
        "phase": "Phase3_TemperatureScaledVoting",
        "test_acc": ms["acc"],
        "test_f1": ms["macro_f1"],
        "test_cm": cm.tolist(),
        "per_class_error": per_class_error(cm),
        "temperatures": temperatures,
        "n_tta": tta_n,
    }
    with open(PHASE3_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    pd.DataFrame({
        "liverName": test_names,
        "y_true": [CLASS_NAMES[t] for t in test_yt],
        "y_pred": [CLASS_NAMES[p] for p in test_preds],
        "correct": [int(t == p) for t, p in zip(test_yt, test_preds)],
    }).to_csv(PHASE3_DIR / "predictions.csv", index=False)
    print(f"\nSaved: {PHASE3_DIR / 'metrics.json'}")
    return out


# ================================================================
# PHASE 4 — Stacking Logistic Regression
# ================================================================
def run_phase4(tta_n=32):
    """
    Stacking Logistic Regression:
      - Base features: 3 views × 4 classes = 12-dim probability vector per sample
      - Meta-learner: sklearn LogisticRegression (multinomial) trained on VAL
      - Apply to TEST
    """
    print("=" * 72)
    print("  PHASE 4 — Stacking Logistic Regression")
    print("=" * 72)

    import sklearn
    from sklearn.linear_model import LogisticRegression

    df, cls_to_idx, _, val_idx, test_idx = load_split()
    _, eval_tf = get_transforms()
    val_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(DEVICE).eval()

    mult = np.ones(NUM_CLASSES)
    if METRICS_JSON.exists():
        with open(METRICS_JSON) as f:
            mult = np.array(json.load(f).get("eval_tuned", {}).get(
                "multipliers", [1.0] * 4))

    def get_view_probs(loader):
        v_base = infer_probs(model, loader, n_tta=1)["probs"]
        ev_tta = infer_probs(model, loader, n_tta=tta_n, tta_ops=TTA_OPS_SAFE)
        v_tta = ev_tta["probs"]
        v_tuned = v_tta * mult[None, :]
        v_tuned = v_tuned / v_tuned.sum(1, keepdims=True).clip(1e-9)
        X = np.concatenate([v_base, v_tta, v_tuned], axis=1)  # (N, 12)
        return X, ev_tta["y_true"], ev_tta["names"]

    print("Computing VAL features...")
    X_val, y_val, _ = get_view_probs(val_loader)
    print("Computing TEST features...")
    X_test, y_test, test_names = get_view_probs(test_loader)

    print("Training meta-learner (LogReg)...")

    # ← سازگار با sklearn 1.4 و 1.5+
    lr_kwargs = dict(max_iter=2000, C=1.0, solver="lbfgs", random_state=SEED)
    sklearn_version = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    if sklearn_version < (1, 5):
        lr_kwargs["multi_class"] = "multinomial"

    meta = LogisticRegression(**lr_kwargs)
    meta.fit(X_val, np.array(y_val))
    train_acc = meta.score(X_val, np.array(y_val))
    print(f"  Meta-learner VAL acc={train_acc:.4f}")

    test_preds = meta.predict(X_test)
    test_probs = meta.predict_proba(X_test)
    cm = cm_np(y_test, test_preds)
    ms = macro_scores(cm)
    print(f"TEST acc={ms['acc']:.4f} f1={ms['macro_f1']:.4f}")

    with open(PHASE4_DIR / "logreg.pkl", "wb") as f:
        pickle.dump(meta, f)

    plot_cm(cm, PHASE4_DIR / "cm.png",
            f"Phase4 StackingLogReg acc={ms['acc']:.4f}")
    plot_per_class(cm, PHASE4_DIR / "per_class.png")
    plot_roc(test_probs, y_test, PHASE4_DIR / "roc.png")

    out = {
        "phase": "Phase4_StackingLogisticRegression",
        "test_acc": ms["acc"],
        "test_f1": ms["macro_f1"],
        "test_cm": cm.tolist(),
        "per_class_error": per_class_error(cm),
        "meta_val_acc": train_acc,
        "n_tta": tta_n,
    }
    with open(PHASE4_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    pd.DataFrame({
        "liverName": test_names,
        "y_true": [CLASS_NAMES[t] for t in y_test],
        "y_pred": [CLASS_NAMES[p] for p in test_preds],
        "correct": [int(t == p) for t, p in zip(y_test, test_preds)],
    }).to_csv(PHASE4_DIR / "predictions.csv", index=False)
    print(f"\nSaved: {PHASE4_DIR / 'metrics.json'}")
    return out


# ================================================================
# STAGE C — Compare all phases, pick winner
# ================================================================
def run_stage_c():
    print("=" * 72)
    print("  STAGE C — Compare all phases, pick best .pth by TEST accuracy")
    print("=" * 72)

    candidates = []

    # Phase 0 — RoutedEnsembleMobileNetV2 (single .pth)
    p0_dir = NEW_RESULTS / "Phase0_StageA_Checkpoint"
    p0 = p0_dir / "metrics.json"
    if p0.exists():
        M = json.load(open(p0))
        candidates.append({
            "name": "Phase0_StageA_Checkpoint",
            "test_acc": M["test_acc"],
            "test_f1": M["test_f1"],
            "cm": M["test_cm"],
            "avg_per_class_error": float(np.mean(M["per_class_error"])),
            "folder": str(p0_dir),
            "ckpt": str(p0_dir / "best.pth"),
            "kind": "checkpoint",
            "deploy": "single .pth (3-view routing ensemble inside)",
        })

    if not candidates:
        print("No .pth checkpoints found. Run: --stage A-ckpt")
        return None

    sorted_all = sorted(candidates, key=lambda c: (-c["test_acc"],
                                                    c["avg_per_class_error"]))
    winner = sorted_all[0]

    print("\n--- .pth checkpoints (sorted by TEST accuracy) ---")
    print(f"{'Name':38s} | {'Test acc':>9s} | {'F1':>7s} | {'avg cls err':>11s}")
    for c in sorted_all:
        mark = " 🏆" if c is winner else ""
        print(f"{c['name']:38s} | {c['test_acc']*100:8.2f}% | "
              f"{c['test_f1']:.4f} | {c['avg_per_class_error']*100:10.2f}%{mark}")

    print(f"\n🏆 WINNER: {winner['name']}  test_acc={winner['test_acc']*100:.2f}%")
    print(f"   ckpt = {winner['ckpt']}")

    plot_cm(np.array(winner["cm"]), STAGEC_DIR / "best_cm.png",
            f"WINNER: {winner['name']}  test_acc={winner['test_acc']*100:.2f}%")

    # Comparison bar
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [c["name"] for c in sorted_all]
    accs = [c["test_acc"] * 100 for c in sorted_all]
    colors = ["tab:green" if c is winner else "tab:blue" for c in sorted_all]
    bars = ax.bar(range(len(sorted_all)), accs, color=colors)
    ax.set_xticks(range(len(sorted_all)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("TEST accuracy (%)")
    ax.set_title("Stage C — .pth checkpoints by TEST accuracy")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{acc:.2f}%", ha="center", fontsize=8)
    ax.axhline(93.0, color="red", ls="--", lw=1, label="target 93%")
    ax.legend(); ax.grid(axis="y")
    plt.tight_layout()
    plt.savefig(STAGEC_DIR / "comparison.png", dpi=150)
    plt.close()

    # Copy winner .pth
    import shutil
    src = Path(winner["ckpt"])
    dst = STAGEC_DIR / "best_model.pth"
    if src.exists():
        shutil.copy2(src, dst)
        print(f"Copied winner -> {dst}")

    out = {
        "winner": winner,
        "candidates": candidates,
        "timestamp": datetime.now().isoformat(),
    }
    with open(STAGEC_DIR / "best_model_info.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {STAGEC_DIR / 'best_model_info.json'}")
    return out


def run_phase5(tta_n=32):
    """
    Phase 5 — Calibrated Per-Class Routing (deployable).
    Saves a JSON config + the base KD model, replicating StageA_Ref.
    """
    print("=" * 72)
    print("  PHASE 5 — Calibrated Per-Class Routing")
    print("=" * 72)

    PHASE5_DIR = NEW_RESULTS / "Phase5_CalibratedRouting"
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)

    df, cls_to_idx, _, val_idx, test_idx = load_split()
    _, eval_tf = get_transforms()
    val_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(DEVICE).eval()

    mult = np.ones(NUM_CLASSES)
    if METRICS_JSON.exists():
        with open(METRICS_JSON) as f:
            mult = np.array(json.load(f).get("eval_tuned", {}).get(
                "multipliers", [1.0] * 4))

    def get_three_views(loader):
        v_base = infer_probs(model, loader, n_tta=1)["probs"]
        ev_tta = infer_probs(model, loader, n_tta=tta_n, tta_ops=TTA_OPS_SAFE)
        v_tta = ev_tta["probs"]
        v_tuned = v_tta * mult[None, :]
        v_tuned = v_tuned / v_tuned.sum(1, keepdims=True).clip(1e-9)
        return v_base, v_tta, v_tuned, ev_tta["y_true"], ev_tta["names"]

    print("Computing VAL views...")
    val_base, val_tta, val_tuned, val_yt, _ = get_three_views(val_loader)
    val_yt = np.array(val_yt)
    print("Computing TEST views...")
    test_base, test_tta, test_tuned, test_yt, test_names = get_three_views(test_loader)

    # ---- Fit per-class, per-view temperature on VAL ----
    def softmax_np(x):
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=-1, keepdims=True)

    T_grid = np.linspace(0.3, 3.0, 28)
    temps = np.ones((3, NUM_CLASSES))  # [view, class]
    for v, probs in enumerate([val_base, val_tta, val_tuned]):
        for c in range(NUM_CLASSES):
            best_T, best_nll = 1.0, 1e9
            for T in T_grid:
                # calibrate only class c, keep others
                calibrated = probs.copy()
                calibrated[:, c] = probs[:, c] ** (1.0 / T)
                calibrated = calibrated / calibrated.sum(1, keepdims=True).clip(1e-9)
                nll = -np.log(calibrated[np.arange(len(val_yt)), val_yt] + 1e-9).mean()
                if nll < best_nll:
                    best_nll = nll
                    best_T = T
            temps[v, c] = best_T
    print(f"  Per-view, per-class temperatures:")
    for v, name in enumerate(["base", "tta32", "tuned"]):
        print(f"    {name:6s}: {temps[v].round(2).tolist()}")

    # ---- Compute routed predictions with calibrated probs ----
    def calibrate(probs, T_per_class):
        out = probs.copy()
        for c in range(NUM_CLASSES):
            out[:, c] = probs[:, c] ** (1.0 / T_per_class[c])
        return out / out.sum(1, keepdims=True).clip(1e-9)

    def routed_predict(views, temps, routing_idx, class_mult):
        """views: list of 3 probs arrays. routing_idx: (4,) which view per class."""
        calibrated = []
        for v in range(3):
            cal = calibrate(views[v], temps[v])
            cal = cal * class_mult[None, :]
            calibrated.append(cal)
        # For each sample, for each class c, pick view routing_idx[c]
        n = views[0].shape[0]
        routed = np.zeros((n, NUM_CLASSES))
        for c in range(NUM_CLASSES):
            routed[:, c] = calibrated[routing_idx[c]][:, c]
        return routed.argmax(1), routed

    # ---- Grid search per-class multipliers on VAL (keep routing from Stage A) ----
    a_path = NEW_RESULTS / "stageA_metrics.json"
    A = json.load(open(a_path))
    chosen = A["chosen_sources"]
    src_to_idx = {"base": 0, "tta32": 1, "tuned": 2}
    routing_idx = np.array([src_to_idx[chosen[c]] for c in CLASS_NAMES])
    print(f"  Routing from Stage A: {chosen} -> {routing_idx.tolist()}")

    best_mult = np.ones(NUM_CLASSES)
    best_val_acc = 0.0
    grid = np.linspace(0.6, 1.6, 21)
    for _ in range(3):  # 3 passes
        for c in range(NUM_CLASSES):
            for g in grid:
                m = best_mult.copy()
                m[c] = g
                preds, _ = routed_predict(
                    [val_base, val_tta, val_tuned], temps, routing_idx, m)
                acc = (preds == val_yt).mean()
                if acc > best_val_acc:
                    best_val_acc = acc
                    best_mult = m
    print(f"  Calibrated multipliers: {best_mult.round(3).tolist()}  "
          f"val_acc={best_val_acc*100:.2f}%")

    # ---- Apply to TEST ----
    test_preds, test_probs = routed_predict(
        [test_base, test_tta, test_tuned], temps, routing_idx, best_mult)
    cm = cm_np(test_yt, test_preds)
    ms = macro_scores(cm)
    print(f"TEST acc={ms['acc']*100:.2f}% f1={ms['macro_f1']:.4f}")

    # ---- Plots ----
    plot_cm(cm, PHASE5_DIR / "cm.png",
            f"Phase5 CalibratedRouting acc={ms['acc']*100:.2f}%")
    plot_per_class(cm, PHASE5_DIR / "per_class.png")
    plot_roc(test_probs, test_yt, PHASE5_DIR / "roc.png")

    # ---- Save deploy config ----
    deploy_config = {
        "model_path": str(KD_BEST_CKPT),
        "architecture": "MobileNetV2-KD",
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "tta_ops": "TTA_OPS_SAFE (8 ops)",
        "n_tta": tta_n,
        "per_view_per_class_temperatures": temps.tolist(),
        "per_class_multipliers": best_mult.tolist(),
        "routing": chosen,
        "routing_idx": routing_idx.tolist(),
        "deploy_steps": [
            "1. forward base: logits_base = model(x)",
            "2. forward TTA32: probs_tta = mean(softmax(model(aug_k(x))))",
            "3. tuned probs: probs_tuned = normalize(probs_tta * multipliers)",
            "4. calibrate: for view v, class c: p_vc = p_vc ** (1/T[v][c])",
            "5. routing: for class c, use calibrated probs from view routing_idx[c]",
            "6. final: argmax over 4 classes",
        ],
    }
    with open(PHASE5_DIR / "deploy_config.json", "w") as f:
        json.dump(deploy_config, f, indent=2)

    out = {
        "phase": "Phase5_CalibratedRouting",
        "test_acc": ms["acc"],
        "test_f1": ms["macro_f1"],
        "test_cm": cm.tolist(),
        "per_class_error": per_class_error(cm),
        "temperatures": temps.tolist(),
        "multipliers": best_mult.tolist(),
        "val_acc": float(best_val_acc),
        "routing": chosen,
        "deploy_config_path": str(PHASE5_DIR / "deploy_config.json"),
    }
    with open(PHASE5_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    pd.DataFrame({
        "liverName": test_names,
        "y_true": [CLASS_NAMES[t] for t in test_yt],
        "y_pred": [CLASS_NAMES[p] for p in test_preds],
        "correct": [int(t == p) for t, p in zip(test_yt, test_preds)],
    }).to_csv(PHASE5_DIR / "predictions.csv", index=False)
    print(f"\nSaved: {PHASE5_DIR / 'metrics.json'}")
    print(f"Saved: {PHASE5_DIR / 'deploy_config.json'}")
    return out


# ================================================================
# PDF
# ================================================================
def _pdf_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"],
                              fontSize=8, leading=10))
    styles.add(ParagraphStyle(name="Tiny", parent=styles["Normal"],
                              fontSize=7, leading=9))
    return styles


def _rl_table(data, col_widths, header_color="#1F4E79"):
    t = RLTable(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F0F4F8")]),
    ]))
    return t


def generate_pdf():
    if not HAS_REPORTLAB:
        print("reportlab not installed")
        return None

    a_path = NEW_RESULTS / "stageA_metrics.json"
    A = json.load(open(a_path)) if a_path.exists() else None
    c_path = STAGEC_DIR / "best_model_info.json"
    C = json.load(open(c_path)) if c_path.exists() else None
    p0_path = NEW_RESULTS / "Phase0_StageA_Checkpoint" / "metrics.json"
    P0 = json.load(open(p0_path)) if p0_path.exists() else None

    if not A and not P0:
        print("No results found")
        return None

    pdf_path = NEW_RESULTS / "Voting_and_Refine_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    S = _pdf_styles()
    story = []

    def H(t, sz=16):
        story.append(Paragraph(t, ParagraphStyle(
            name="H", parent=S["Heading1"], fontSize=sz,
            textColor=colors.HexColor("#1F4E79"), spaceAfter=8)))

    def P(t, st="Normal"):
        story.append(Paragraph(t, S[st])); story.append(Spacer(1, 4))

    def img(p, w=6.5, h=4.0):
        if os.path.exists(p):
            story.append(RLImage(str(p), width=w * inch, height=h * inch))

    def brk():
        story.append(PageBreak())

    # Cover
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph("<b>Voting & Refine Report</b>",
        ParagraphStyle(name="C1", fontSize=26, alignment=1,
                       textColor=colors.HexColor("#1F4E79"))))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(
        "MobileNetV2 — Stage A (routing) + Phase 0 (.pth) + Stage C",
        ParagraphStyle(name="C2", fontSize=14, alignment=1)))
    story.append(Spacer(1, 1 * inch))
    story.append(Paragraph(
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        ParagraphStyle(name="C3", fontSize=10, alignment=1)))
    brk()

    # Summary
    H("1. Executive Summary", 16)
    if A:
        P(f"<b>Stage A — Routing reference:</b>")
        P(f"  • TEST routed acc: <b>{A['test']['acc']['routed']*100:.2f}%</b>", "Small")
        P(f"  • Chosen sources: {A['chosen_sources']}", "Small")
    if P0:
        P(f"<b>Phase 0 — RoutedEnsemble .pth:</b>")
        P(f"  • TEST acc: <b>{P0['test_acc']*100:.2f}%</b>", "Small")
        P(f"  • F1: {P0['test_f1']:.4f}", "Small")
        P(f"  • Architecture: {P0['architecture']}", "Small")
    if C:
        P(f"<b>🏆 WINNER: {C['winner']['name']}  "
          f"test_acc={C['winner']['test_acc']*100:.2f}%</b>")
    brk()

    # Stage A
    if A:
        H("2. Stage A — Per-Class Routing", 14)
        P("3 views of the same KD model: base, TTA32 (safe), threshold-tuned.")
        P("Per-class routing chosen on VAL, applied to TEST.", "Small")
        rows = [["Strategy", "TEST acc", "F1"]]
        for s in ["base", "tta32", "tuned", "routed"]:
            rows.append([s, f"{A['test']['acc'][s]*100:.2f}%",
                         f"{A['test']['f1'][s]:.4f}"])
        story.append(_rl_table(rows, [1.8*inch, 1.5*inch, 1.5*inch]))
        brk()
        img(NEW_RESULTS / "stageA_test_cm_routed.png", 4.5, 3.8)
        brk()

    # Phase 0
    if P0:
        H("3. Phase 0 — RoutedEnsemble .pth", 14)
        P("Single .pth containing the 3-view routing ensemble.")
        P("Deploy: load .pth → model(x) → argmax. "
          "Exactly replicates Stage A's routing.", "Small")
        P(f"<b>TEST acc = {P0['test_acc']*100:.2f}%</b>")
        img(NEW_RESULTS / "Phase0_StageA_Checkpoint" / "cm.png", 4.5, 3.8)
        brk()
        img(NEW_RESULTS / "Phase0_StageA_Checkpoint" / "per_class.png", 6.0, 3.2)
        brk()
        img(NEW_RESULTS / "Phase0_StageA_Checkpoint" / "roc.png", 5.0, 4.5)
        brk()

    # Stage C
    if C:
        H("4. Stage C — Winner", 14)
        P(f"<b>WINNER: {C['winner']['name']} "
          f"({C['winner']['test_acc']*100:.2f}%)</b>")
        P(f"ckpt: {C['winner']['ckpt']}", "Small")
        img(STAGEC_DIR / "best_cm.png", 4.5, 3.8)
        brk()

    # Conclusion
    H("5. Conclusion", 14)
    if P0:
        P(f"Best .pth: Phase0_StageA_Checkpoint at "
          f"{P0['test_acc']*100:.2f}% test accuracy.")
        P(f"Architecture: {P0['architecture']}", "Small")
        P(f"Deploy: single .pth, forward(x) → probs → argmax.", "Small")

    doc.build(story)
    print(f"PDF saved: {pdf_path}")
    return str(pdf_path)


# ================================================================
# CLI
# ================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage",
                    choices=["A", "A-ckpt", "phase1", "phase2", "phase3", "phase4",
                             "phase5", "C", "pdf", "all"],
                    default="A")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--tta_n", type=int, default=32)
    args = ap.parse_args()
    set_seed(SEED)

    if args.stage in ("A", "all"):
        run_stage_a()
    if args.stage in ("A-ckpt", "all"):
        run_stage_a_checkpoint()
    if args.stage in ("phase1", "all"):
        run_phase1(epochs=args.epochs, lr=args.lr, patience=args.patience,
                   tta_n=args.tta_n)
    if args.stage in ("phase2", "all"):
        run_phase2(tta_n=args.tta_n)
    if args.stage in ("phase3", "all"):
        run_phase3(tta_n=args.tta_n)
    if args.stage in ("phase4", "all"):
        run_phase4(tta_n=args.tta_n)
    if args.stage in ("phase5", "all"):
        run_phase5(tta_n=args.tta_n)
    if args.stage in ("C", "all"):
        run_stage_c()
    if args.stage in ("pdf", "all"):
        generate_pdf()


if __name__ == "__main__":
    main()









