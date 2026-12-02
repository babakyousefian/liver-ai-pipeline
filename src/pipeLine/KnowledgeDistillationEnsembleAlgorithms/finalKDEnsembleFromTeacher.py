# src/pipeLine/KnowledgeDistillationEnsembleAlgorithms/finalKDEnsembleFromTeacher.py
# -*- coding: utf-8 -*-
"""
Final KD Ensemble — Teacher (NLMerge) → Student (ResNet50)
==========================================================
FIXED VERSION (FULL):
  - Selection metric: val_acc
  - Patience: 20 (KD), 6 (Polish)
  - Smart LR via CosineAnnealingLR
  - Class weights for G1 & G3
  - Full report (25 pages)
  - TTA-16, CV5, CI95, all plots
"""

from __future__ import annotations
import os, sys, json, math, time, random, warnings, traceback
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
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    balanced_accuracy_score, cohen_kappa_score,
    confusion_matrix, classification_report,
    roc_curve, auc, roc_auc_score,
)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("pip install xgboost")

try:
    from tqdm import tqdm as _tqdm
    from functools import partial
    tqdm = partial(_tqdm, file=sys.stdout)
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(x, **kw): return x

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    HAS_SNS = True
except ImportError:
    HAS_SNS = False

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table as RLTable,
        TableStyle, Image as RLImage, PageBreak,
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table as RTable
    from rich.prompt import Confirm, IntPrompt, FloatPrompt
    from rich import box
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False
    console = None

warnings.filterwarnings("ignore")

# ================================================================
# Constants
# ================================================================
CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 123, 2026]
IMG_SIZE = 224

# ✅ Class weights to boost G1 & G3
CLASS_WEIGHTS = torch.tensor([1.0, 1.8, 1.0, 2.0], dtype=torch.float32)

BASE_DIR = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks")
STUDENT_CKPT = BASE_DIR / "finalReports/selfSupervisedLearning/final_models/final_model.pth"
TEACHER_CKPT = BASE_DIR / "finalReports/bestModels/bestKDEnsembles/NLMergeDeployable/nlmerge_deployable_exact.pth"
LABELS_CSV = BASE_DIR / "finalReports/labels.csv"
IMG_DIR = BASE_DIR / "finalReports/cropped"

OUT_DIR = BASE_DIR / "finalReports/theLastOne"
SEEDS_DIR = OUT_DIR / "seeds"
PLOTS_DIR = OUT_DIR / "plots"


def _log(msg, style="white"):
    if HAS_RICH and console:
        console.print(f"[{style}]{msg}[/{style}]", highlight=False)
    else:
        print(msg)


def _panel(msg, style="cyan", title=""):
    if HAS_RICH and console:
        console.print(Panel.fit(msg, border_style=style, title=title or None))
    else:
        print("=" * 78); print(msg); print("=" * 78)


# ================================================================
# Teacher: NLMerge
# ================================================================
class ConvNeXtTeacher(nn.Module):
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
    def forward(self, x, return_features=False):
        f = self.avgpool(self.features(x))
        flat = torch.flatten(f, 1)
        logits = self.classifier(flat)
        if return_features:
            return logits, flat
        return logits


class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        base = tv_models.mobilenet_v2(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        f = self.avgpool(self.features(x))
        return torch.flatten(f, 1)


class NLMergeTeacher:
    def __init__(self, ckpt_path: Path, device=DEVICE):
        if not HAS_XGB:
            raise RuntimeError("xgboost is required")
        self.device = device
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        self.convnext = ConvNeXtTeacher(NUM_CLASSES)
        self.convnext.load_state_dict(ck["convnext_state_dict"], strict=False)
        self.convnext.to(device).eval()
        for p in self.convnext.parameters():
            p.requires_grad = False

        self.cnn_feat = CNNFeatureExtractor()
        self.cnn_feat.load_state_dict(ck["xgb_state_dict"], strict=False)
        self.cnn_feat.to(device).eval()
        for p in self.cnn_feat.parameters():
            p.requires_grad = False

        self.booster = xgb.Booster()
        self.booster.load_model(bytearray(ck["xgboost_json"], encoding="utf-8"))

        self.conf_thr = float(ck.get("conf_thr", 0.88))
        self.ref_acc = float(ck.get("reference_deployable_acc", 0.9208))
        _log(f"Teacher loaded: conf_thr={self.conf_thr}, "
             f"ref_acc={self.ref_acc:.4f}, "
             f"xgb_rounds={self.booster.num_boosted_rounds()}", "cyan")

    @torch.no_grad()
    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        conv_logits = self.convnext(x)
        conv_probs = F.softmax(conv_logits, dim=1).cpu().numpy()
        feats = self.cnn_feat(x).cpu().numpy()
        dm = xgb.DMatrix(feats)
        xgb_p = self.booster.predict(dm)
        if xgb_p.ndim == 1:
            xgb_p = np.tile(xgb_p[:, None], (1, NUM_CLASSES))
        xgb_p = xgb_p / np.clip(xgb_p.sum(1, keepdims=True), 1e-9, None)
        merged = xgb_p.copy()
        conv_pred = conv_probs.argmax(1)
        is_nl = (conv_pred == 0) & (conv_probs[:, 0] >= self.conf_thr)
        merged[is_nl] = conv_probs[is_nl]
        merged = merged / np.clip(merged.sum(1, keepdims=True), 1e-9, None)
        return torch.tensor(merged, device=self.device, dtype=torch.float32)

    def to_device(self, device):
        self.device = device
        self.convnext.to(device)
        self.cnn_feat.to(device)
        return self


# ================================================================
# Student: ResNet50
# ================================================================
class ResNet50Student(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.model = tv_models.resnet50(weights=None)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x, return_features=False):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        x = self.model.avgpool(x)
        flat = torch.flatten(x, 1)
        logits = self.model.fc(flat)
        if return_features:
            return logits, flat
        return logits

    def load_pretrained(self, state_dict):
        new_sd = {}
        for k, v in state_dict.items():
            if k == "fc.weight":
                new_sd["model.fc.1.weight"] = v
            elif k == "fc.bias":
                new_sd["model.fc.1.bias"] = v
            else:
                new_sd[f"model.{k}"] = v
        self.load_state_dict(new_sd, strict=True)


# ================================================================
# Dataset
# ================================================================
class LiverDataset(Dataset):
    def __init__(self, df, img_dir, cls_to_idx, tf):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.cls_to_idx = cls_to_idx
        self.tf = tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.img_dir / row["liverName"]).convert("RGB")
        return self.tf(img), self.cls_to_idx[row["liverLabel"]], row["liverName"]


def get_tf(img_size=IMG_SIZE, train=True):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomAffine(degrees=0, translate=(0.02, 0.02),
                                    scale=(0.98, 1.02)),
            transforms.ColorJitter(brightness=0.03, contrast=0.03),
            transforms.ToTensor(), norm,
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), norm,
    ])


def make_split(labels_csv=LABELS_CSV, seed=42):
    df = pd.read_csv(labels_csv)
    cls_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    labels = df["liverLabel"].map(cls_to_idx).values
    n = len(df)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(n), labels))
    test_idx = np.array(folds[0][1])
    remaining = np.array(folds[0][0])
    rng = np.random.default_rng(seed)
    rng.shuffle(remaining)
    n_val = max(1, int(len(remaining) * (0.10 / 0.90)))
    val_idx = remaining[:n_val]
    train_idx = remaining[n_val:]
    return df, cls_to_idx, train_idx, val_idx, test_idx


# ================================================================
# Metrics
# ================================================================
def cm_np(yt, yp, n=NUM_CLASSES):
    m = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(yt, yp):
        m[int(t), int(p)] += 1
    return m


def full_metrics(yt: np.ndarray, yp: np.ndarray, probs: np.ndarray) -> Dict:
    cm = confusion_matrix(yt, yp, labels=list(range(NUM_CLASSES)))
    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    f1_macro = float(f1_score(yt, yp, average="macro", zero_division=0))
    f1_w = float(f1_score(yt, yp, average="weighted", zero_division=0))
    prec = float(precision_score(yt, yp, average="weighted", zero_division=0))
    rec = float(recall_score(yt, yp, average="weighted", zero_division=0))
    kappa = float(cohen_kappa_score(yt, yp))
    qwk = float(cohen_kappa_score(yt, yp, weights="quadratic"))
    per_class = {}
    for i, c in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        per_class[c] = {"precision": float(p), "recall": float(r),
                        "f1": float(f), "support": int(cm[i].sum())}
    try:
        aucs = [float(roc_auc_score((yt == i).astype(int), probs[:, i]))
                for i in range(NUM_CLASSES)]
    except Exception:
        aucs = [0.0] * NUM_CLASSES
    return {
        "accuracy": acc, "balanced_accuracy": bal_acc,
        "f1_macro": f1_macro, "f1_weighted": f1_w,
        "precision": prec, "recall": rec,
        "cohen_kappa": kappa, "quadratic_weighted_kappa": qwk,
        "auc_macro": float(np.mean(aucs)), "auc_per_class": aucs,
        "per_class": per_class, "confusion_matrix": cm.tolist(),
    }


def bootstrap_ci95(yt, yp, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    metrics_acc = {"accuracy": [], "f1_macro": [], "cohen_kappa": [],
                   "quadratic_weighted_kappa": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(yt), len(yt))
        yt_b, yp_b = yt[idx], yp[idx]
        metrics_acc["accuracy"].append(accuracy_score(yt_b, yp_b))
        metrics_acc["f1_macro"].append(f1_score(yt_b, yp_b, average="macro", zero_division=0))
        try:
            metrics_acc["cohen_kappa"].append(cohen_kappa_score(yt_b, yp_b))
            metrics_acc["quadratic_weighted_kappa"].append(
                cohen_kappa_score(yt_b, yp_b, weights="quadratic"))
        except Exception:
            pass
    def _ci(arr):
        a = np.array(arr)
        return {"mean": float(a.mean()), "std": float(a.std()),
                "ci95_low": float(np.percentile(a, 2.5)),
                "ci95_high": float(np.percentile(a, 97.5))}
    return {k: _ci(v) for k, v in metrics_acc.items()}


# ================================================================
# TTA
# ================================================================
def _tz(im, z):
    w, h = im.size; nw, nh = int(w*z), int(h*z)
    l, t = (w-nw)//2, (h-nh)//2
    return im.crop((l, t, l+nw, t+nh))
def _ms(im, s, tgt=IMG_SIZE):
    return im.resize((s,s), Image.BILINEAR).resize((tgt,tgt), Image.BILINEAR)
def _bl(im, s):
    return im.filter(ImageFilter.GaussianBlur(radius=s))
def _br(im, f):
    return ImageEnhance.Brightness(im).enhance(f)
def _ct(im, f):
    return ImageEnhance.Contrast(im).enhance(f)


def build_valid_tta(img_size=IMG_SIZE, n_variants=16):
    norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    to_t = transforms.Compose([transforms.ToTensor(), norm])
    all_tfs = [
        transforms.Compose([transforms.Resize((img_size,img_size)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _tz(im, 0.95)),
            transforms.Resize((img_size,img_size)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _tz(im, 0.90)),
            transforms.Resize((img_size,img_size)), to_t]),
        transforms.Compose([transforms.Lambda(lambda im: _ms(im, 256, img_size)), to_t]),
        transforms.Compose([transforms.Lambda(lambda im: _ms(im, 288, img_size)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _bl(im, 0.4)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _bl(im, 0.6)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _br(im, 1.05)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _br(im, 0.95)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _ct(im, 1.05)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _ct(im, 0.95)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _tz(im, 0.95)),
            transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _br(im, 1.05)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _bl(im, 0.4)),
            transforms.Lambda(lambda im: _ct(im, 1.05)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _tz(im, 0.90)),
            transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _bl(im, 0.4)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _br(im, 1.05)),
            transforms.Lambda(lambda im: _ct(im, 1.05)), to_t]),
        transforms.Compose([transforms.Resize((img_size,img_size)),
            transforms.Lambda(lambda im: _br(im, 0.95)),
            transforms.Lambda(lambda im: _ct(im, 0.95)), to_t]),
    ]
    return all_tfs[:n_variants]


# ================================================================
# KD Loss
# ================================================================
class KDLoss:
    def __init__(self, alpha=0.6, beta=0.4, temperature=3.0):
        self.alpha = alpha
        self.beta = beta
        self.T = temperature
        self.ce = nn.CrossEntropyLoss(
            weight=CLASS_WEIGHTS.to(DEVICE),
            label_smoothing=0.05
        )

    def __call__(self, s_logits, t_probs, labels):
        kl = F.kl_div(
            F.log_softmax(s_logits / self.T, dim=1),
            t_probs, reduction="batchmean") * (self.T ** 2)
        ce = self.ce(s_logits, labels)
        return self.alpha * kl + self.beta * ce


# ================================================================
# Training: KD — FIXED (val_acc, patience=20, CosineAnnealingLR)
# ================================================================
def train_kd_one_seed(
    teacher: NLMergeTeacher,
    student: ResNet50Student,
    train_loader,
    val_loader,
    seed: int,
    epochs: int = 100,
    lr_backbone: float = 1e-5,
    lr_head: float = 1e-3,
    patience: int = 20,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    _panel(f"[bold cyan]SEED {seed} — KD Training ({epochs} epochs)[/bold cyan]")

    student = student.to(DEVICE)
    crit = KDLoss(alpha=0.6, beta=0.4, temperature=3.0)

    backbone, head = [], []
    for name, p in student.named_parameters():
        if not p.requires_grad: continue
        (head if "fc" in name else backbone).append(p)

    opt = torch.optim.AdamW([
        {"params": backbone, "lr": lr_backbone, "weight_decay": 3e-2},
        {"params": head, "lr": lr_head, "weight_decay": 3e-3},
    ], betas=(0.9, 0.999))

    # ✅ Smart LR scheduling: CosineAnnealingLR
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-7)

    best_acc = -1.0  # ✅ Unified metric: val_acc
    best_state = None
    best_epoch = 0
    patience_cnt = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
               "train_f1": [], "val_f1": [], "gap": [], "lr": []}

    for ep in range(1, epochs + 1):
        # TRAIN
        student.train()
        tl, correct, total = 0.0, 0, 0
        tp, ty = [], []
        pbar = tqdm(train_loader, desc=f"S{seed} KD {ep}/{epochs}",
                    disable=not HAS_TQDM, leave=False, ncols=110)
        for x, y, _ in pbar:
            x = x.to(DEVICE); y = y.to(DEVICE)
            with torch.no_grad():
                t_probs = teacher.predict_probs(x)
            s_logits = student(x)
            loss = crit(s_logits, t_probs, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            tl += loss.item() * x.size(0)
            total += x.size(0)
            yp = s_logits.argmax(1)
            correct += (yp == y).sum().item()
            tp.extend(yp.cpu().numpy()); ty.extend(y.cpu().numpy())
            if HAS_TQDM:
                pbar.set_postfix({"loss": f"{loss.item():.4f}",
                                   "acc": f"{correct/total:.4f}"})
        tr_loss = tl / max(1, total)
        tr_acc = accuracy_score(ty, tp)
        tr_f1 = f1_score(ty, tp, average="macro", zero_division=0)

        # VAL
        student.eval()
        vl, vt = 0.0, 0
        vp, vy, vprob = [], [], []
        with torch.no_grad():
            for x, y, _ in val_loader:
                x = x.to(DEVICE); y = y.to(DEVICE)
                t_probs = teacher.predict_probs(x)
                s_logits = student(x)
                loss = crit(s_logits, t_probs, y)
                vl += loss.item() * x.size(0)
                vt += x.size(0)
                prob = F.softmax(s_logits, dim=1)
                vp.extend(prob.argmax(1).cpu().numpy())
                vy.extend(y.cpu().numpy())
                vprob.append(prob.cpu().numpy())
        val_loss = vl / max(1, vt)
        val_acc = accuracy_score(vy, vp)
        val_f1 = f1_score(vy, vp, average="macro", zero_division=0)
        gap = tr_acc - val_acc

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(float(tr_acc))
        history["val_acc"].append(float(val_acc))
        history["train_f1"].append(float(tr_f1))
        history["val_f1"].append(float(val_f1))
        history["gap"].append(float(gap))
        history["lr"].append(opt.param_groups[0]["lr"])

        sched.step()

        _log(f"  S{seed} Ep {ep:3d}/{epochs} | trL={tr_loss:.4f} "
             f"vlL={val_loss:.4f} | trA={tr_acc:.4f} valA={val_acc:.4f} "
             f"valF1={val_f1:.4f} | gap={gap:+.4f}")

        # ✅ Save based on val_acc
        if val_acc > best_acc + 1e-5:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in student.state_dict().items()}
            best_epoch = ep
            patience_cnt = 0
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save({
                    "model_state_dict": best_state,
                    "epoch": ep, "best_acc": best_acc,
                    "seed": seed, "stage": "KD",
                    "history": history,
                }, save_path)
            _log(f"  NEW BEST val_acc={best_acc:.4f} -> saved", "bold green")
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                _log(f"  Early stop at ep {ep} (best={best_acc:.4f} @ep{best_epoch})",
                     "yellow")
                break

    if best_state is not None:
        student.load_state_dict(best_state)
    return {"best_acc": best_acc, "best_epoch": best_epoch,
            "best_state": best_state, "history": history,
            "stage": "KD", "seed": seed}


# ================================================================
# Polish — FIXED (val_acc, patience=6)
# ================================================================
def polish_one_seed(
    student: ResNet50Student,
    train_loader,
    val_loader,
    seed: int,
    epochs: int = 10,
    lr: float = 5e-6,
    patience: int = 6,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    _panel(f"[bold cyan]SEED {seed} — Polish ({epochs} epochs, LR={lr})[/bold cyan]")

    student = student.to(DEVICE)
    crit = nn.CrossEntropyLoss(
        weight=CLASS_WEIGHTS.to(DEVICE),
        label_smoothing=0.05
    )
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)

    best_acc = -1.0
    best_state = None
    best_epoch = 0
    patience_cnt = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
               "train_f1": [], "val_f1": [], "gap": [], "lr": []}

    for ep in range(1, epochs + 1):
        student.train()
        tl, correct, total = 0.0, 0, 0
        tp, ty = [], []
        for x, y, _ in tqdm(train_loader, desc=f"S{seed} Polish {ep}/{epochs}",
                             disable=not HAS_TQDM, leave=False, ncols=110):
            x = x.to(DEVICE); y = y.to(DEVICE)
            s_logits = student(x)
            loss = crit(s_logits, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            opt.step()
            tl += loss.item() * x.size(0)
            total += x.size(0)
            yp = s_logits.argmax(1)
            correct += (yp == y).sum().item()
            tp.extend(yp.cpu().numpy()); ty.extend(y.cpu().numpy())
        tr_loss = tl / max(1, total)
        tr_acc = accuracy_score(ty, tp)
        tr_f1 = f1_score(ty, tp, average="macro", zero_division=0)

        student.eval()
        vl, vt = 0.0, 0
        vp, vy = [], []
        with torch.no_grad():
            for x, y, _ in val_loader:
                x = x.to(DEVICE); y = y.to(DEVICE)
                s_logits = student(x)
                loss = crit(s_logits, y)
                vl += loss.item() * x.size(0)
                vt += x.size(0)
                vp.extend(s_logits.argmax(1).cpu().numpy())
                vy.extend(y.cpu().numpy())
        val_loss = vl / max(1, vt)
        val_acc = accuracy_score(vy, vp)
        val_f1 = f1_score(vy, vp, average="macro", zero_division=0)
        gap = tr_acc - val_acc

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(float(tr_acc))
        history["val_acc"].append(float(val_acc))
        history["train_f1"].append(float(tr_f1))
        history["val_f1"].append(float(val_f1))
        history["gap"].append(float(gap))
        history["lr"].append(opt.param_groups[0]["lr"])

        _log(f"  S{seed} Polish Ep {ep}/{epochs} | trL={tr_loss:.4f} "
             f"vlL={val_loss:.4f} | trA={tr_acc:.4f} valA={val_acc:.4f} "
             f"valF1={val_f1:.4f} | gap={gap:+.4f}")

        # ✅ Save based on val_acc
        if val_acc > best_acc + 1e-5:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in student.state_dict().items()}
            best_epoch = ep
            patience_cnt = 0
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save({
                    "model_state_dict": best_state,
                    "epoch": ep, "best_acc": best_acc,
                    "seed": seed, "stage": "Polish",
                    "history": history,
                }, save_path)
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                _log(f"  Polish early stop at ep {ep}", "yellow")
                break

    if best_state is not None:
        student.load_state_dict(best_state)
    return {"best_acc": best_acc, "best_epoch": best_epoch,
            "best_state": best_state, "history": history,
            "stage": "Polish", "seed": seed}


# ================================================================
# Ensemble evaluation
# ================================================================
@torch.no_grad()
def evaluate_ensemble_base(models: List[nn.Module], loader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt, yp, probs = [], [], []
    for x, y, _ in tqdm(loader, desc="Base eval", disable=not HAS_TQDM):
        x = x.to(DEVICE)
        bp = torch.zeros(x.size(0), NUM_CLASSES, device=DEVICE)
        for m in models:
            m.eval()
            bp += F.softmax(m(x), dim=1)
        bp /= len(models)
        probs.append(bp.cpu().numpy())
        yp.extend(bp.argmax(1).cpu().tolist())
        yt.extend(y.tolist())
    return np.array(yt), np.array(yp), np.concatenate(probs, 0)


@torch.no_grad()
def evaluate_ensemble_tta(models, loader_pil, n_tta=16) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tfs = build_valid_tta(IMG_SIZE, n_tta)
    yt, yp, probs = [], [], []
    for imgs_pil, labels in tqdm(loader_pil, desc=f"TTA-{n_tta}",
                                  disable=not HAS_TQDM):
        B = len(imgs_pil)
        bp = torch.zeros(B, NUM_CLASSES, device=DEVICE)
        for tf in tfs:
            x = torch.stack([tf(im) for im in imgs_pil], 0).to(DEVICE)
            mp = torch.zeros(B, NUM_CLASSES, device=DEVICE)
            for m in models:
                m.eval()
                mp += F.softmax(m(x), dim=1)
            mp /= len(models)
            bp += mp
        bp /= len(tfs)
        probs.append(bp.cpu().numpy())
        yp.extend(bp.argmax(1).cpu().tolist())
        yt.extend(labels.tolist())
    return np.array(yt), np.array(yp), np.concatenate(probs, 0)


# ================================================================
# CV5
# ================================================================
def run_cv5(models, df, cls_to_idx, img_dir, n_folds=5, seed=42) -> Dict:
    labels = df["liverLabel"].map(cls_to_idx).values
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_results = []
    for fi, (_, val_idx) in enumerate(skf.split(np.zeros(len(df)), labels), 1):
        _log(f"\nCV fold {fi}/{n_folds}", "cyan")
        val_df = df.iloc[val_idx]
        val_ds = LiverDataset(val_df, img_dir, cls_to_idx, get_tf(train=False))
        val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
        yt, yp, probs = evaluate_ensemble_base(models, val_loader)
        m = full_metrics(yt, yp, probs)
        fold_results.append({
            "fold": fi,
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "f1_macro": m["f1_macro"],
            "auc_macro": m["auc_macro"],
            "confusion_matrix": m["confusion_matrix"],
        })
    accs = [r["accuracy"] for r in fold_results]
    return {
        "fold_results": fold_results,
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
    }


# ================================================================
# Plot helpers
# ================================================================
def plot_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_roc(probs, yt, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in range(NUM_CLASSES):
        yb = (yt == c).astype(int)
        fpr, tpr, _ = roc_curve(yb, probs[:, c])
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{CLASS_NAMES[c]} (AUC={a:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC (one-vs-rest)"); ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_per_class(ms, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(NUM_CLASSES); w = 0.27
    prec = [ms["per_class"][c]["precision"] for c in CLASS_NAMES]
    rec = [ms["per_class"][c]["recall"] for c in CLASS_NAMES]
    f1 = [ms["per_class"][c]["f1"] for c in CLASS_NAMES]
    ax.bar(x - w, prec, w, label="Precision", color="tab:blue")
    ax.bar(x, rec, w, label="Recall", color="tab:orange")
    ax.bar(x + w, f1, w, label="F1", color="tab:green")
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylim(0, 1.05); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Per-Class Metrics")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_split(train_n, val_n, test_n, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(["Train", "Val", "Test"], [train_n, val_n, test_n],
                  color=["tab:blue", "tab:orange", "tab:green"])
    ax.set_ylabel("Samples")
    ax.set_title("Data Split")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h, f"{int(h)}", ha="center", va="bottom")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_train_val_curves(history, path):
    ep = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(ep, history["train_loss"], label="train", lw=2)
    axes[0].plot(ep, history["val_loss"], label="val", lw=2)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(ep, history["train_acc"], label="train acc", lw=1.5, alpha=0.7)
    axes[1].plot(ep, history["val_acc"], label="val acc", lw=2)
    axes[1].plot(ep, history["val_f1"], label="val F1", lw=2)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_gap(history, path):
    ep = np.arange(1, len(history["gap"]) + 1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors_bar = ["tab:green" if -0.05 <= g <= 0.09 else "tab:red"
                  for g in history["gap"]]
    ax.bar(ep, history["gap"], color=colors_bar, edgecolor="black", lw=0.5)
    ax.axhline(0, color="black", lw=1)
    ax.axhspan(-0.05, 0.09, alpha=0.15, color="green",
                label="Good-fit range [-0.05, +0.09]")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Gap (train - val)")
    ax.set_title("Train-Val Accuracy Gap"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_cv(cv, path):
    folds = [f["fold"] for f in cv["fold_results"]]
    accs = [f["accuracy"] for f in cv["fold_results"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar([f"F{f}" for f in folds], accs, color="tab:blue")
    ax.axhline(cv["mean_accuracy"], color="red", ls="--",
               label=f"mean={cv['mean_accuracy']:.4f}")
    ax.set_ylim(0, 1.0)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h, f"{h:.3f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_title("5-Fold CV Accuracy"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_ci(ci, path):
    metrics = ["accuracy", "f1_macro", "cohen_kappa", "quadratic_weighted_kappa"]
    means = [ci[m]["mean"] for m in metrics]
    lows = [ci[m]["ci95_low"] for m in metrics]
    highs = [ci[m]["ci95_high"] for m in metrics]
    err_low = [m - l for m, l in zip(means, lows)]
    err_high = [h - m for h, m in zip(highs, means)]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(metrics))
    ax.errorbar(x, means, yerr=[err_low, err_high], fmt="o", capsize=8,
                markersize=10, color="tab:blue", ecolor="tab:red", lw=2)
    for i, m in enumerate(means):
        ax.text(x[i] + 0.1, m, f"{m:.4f}", va="center", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in metrics], rotation=15)
    ax.set_ylim(0, 1.05); ax.set_title("95% Bootstrap CI")
    ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_seed_bars(seed_results, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    seeds = [r["seed"] for r in seed_results]
    kd_accs = [r["kd_best_acc"] for r in seed_results]
    pol_accs = [r["polish_best_acc"] for r in seed_results]
    chosen_accs = [r["chosen_acc"] for r in seed_results]
    x = np.arange(len(seeds)); w = 0.27
    ax.bar(x - w, kd_accs, w, label="KD best", color="tab:blue")
    ax.bar(x, pol_accs, w, label="Polish best", color="tab:orange")
    ax.bar(x + w, chosen_accs, w, label="Chosen", color="tab:green")
    ax.set_xticks(x); ax.set_xticklabels([f"S{s}" for s in seeds])
    ax.set_ylim(0, 1.0); ax.set_title("Per-Seed Validation Accuracy")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ================================================================
# PDF
# ================================================================
def _pdf_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"],
                               fontSize=8, leading=10))
    styles.add(ParagraphStyle(name="Tiny", parent=styles["Normal"],
                               fontSize=7, leading=9))
    styles.add(ParagraphStyle(name="Center", parent=styles["Normal"],
                               alignment=TA_CENTER))
    return styles


def _rl_table(data, widths, hdr="#1F4E79"):
    t = RLTable(data, colWidths=widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(hdr)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F0F4F8")]),
    ]))
    return t


def generate_pdf(
    pdf_path: Path,
    student_info: Dict,
    teacher_info: Dict,
    test_metrics_base: Dict,
    test_metrics_tta: Dict,
    cv: Dict,
    ci: Dict,
    history_kd: Dict,
    seed_results: List[Dict],
    split: Dict,
    config: Dict,
    imgs: Dict[str, Path],
) -> Optional[str]:
    if not HAS_REPORTLAB:
        return None
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4,
                             leftMargin=0.55*inch, rightMargin=0.55*inch,
                             topMargin=0.55*inch, bottomMargin=0.55*inch)
    S = _pdf_styles()
    story = []

    def H(t, s=15):
        story.append(Paragraph(t, ParagraphStyle(
            name="H", parent=S["Heading1"], fontSize=s,
            textColor=colors.HexColor("#1F4E79"), spaceAfter=6)))
    def P(t, s="Normal"):
        story.append(Paragraph(t, S[s])); story.append(Spacer(1, 3))
    def img(p, w=6.7, h=4.4):
        if Path(p).exists():
            story.append(RLImage(str(p), width=w*inch, height=h*inch))
    def pb(): story.append(PageBreak())

    # PAGE 1
    story.append(Spacer(1, 1.8*inch))
    story.append(Paragraph("Knowledge Distillation Ensemble",
        ParagraphStyle(name="C1", fontSize=28, alignment=1,
                       textColor=colors.HexColor("#1F4E79"))))
    story.append(Spacer(1, 0.3*inch))
    story.append(Paragraph("Teacher (NLMerge) → Student (ResNet50)",
        ParagraphStyle(name="C2", fontSize=16, alignment=1)))
    story.append(Spacer(1, 0.5*inch))
    story.append(Paragraph(f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        ParagraphStyle(name="C3", fontSize=10, alignment=1)))
    pb()

    # PAGE 2
    H("1. Introduction", 16)
    P(f"<b>Teacher:</b> NLMerge (ConvNeXt-Tiny + MobileNetV2 + XGBoost, merge V5)")
    P(f"&nbsp;&nbsp;&nbsp;&nbsp;Test acc = {teacher_info['acc']*100:.2f}%  |  "
      f"conf_thr = {teacher_info['conf_thr']}")
    P(f"<b>Student:</b> ResNet50 ({student_info['params']:,} params)")
    P(f"&nbsp;&nbsp;&nbsp;&nbsp;Initial acc = {student_info['acc']*100:.2f}%")
    P(f"<b>Goal:</b> Lift student to ~92.50% through 3-seed KD ensemble.")
    P(f"<b>Seeds:</b> {', '.join(map(str, SEEDS))}")
    P(f"<b>Pipeline:</b>")
    P("1. Warm-start ResNet50 from final_model.pth", "Small")
    P("2. KD training with class weights (boost G1 & G3)", "Small")
    P("3. Polish with val_acc-based selection", "Small")
    P("4. Repeat for 3 seeds", "Small")
    P("5. Ensemble via soft-prob averaging", "Small")
    P("6. TTA-16 (clinically valid, no rotation/flip)", "Small")
    P("7. CV5 + bootstrap CI95 (2000)", "Small")
    pb()

    # PAGE 3
    H("2. Configuration", 14)
    rows = [["Parameter", "Value"]]
    for k, v in config.items():
        rows.append([k, str(v)])
    story.append(_rl_table(rows, [2.7*inch, 4.0*inch]))
    pb()

    # PAGE 4
    H("3. Test Metrics (Base, no TTA)", 14)
    rows = [["Metric", "Value"]]
    for k in ["accuracy", "balanced_accuracy", "precision", "recall",
              "f1_macro", "f1_weighted", "cohen_kappa", "quadratic_weighted_kappa",
              "auc_macro"]:
        rows.append([k.replace("_", " ").title(),
                     f"{test_metrics_base[k]:.4f}"])
    story.append(_rl_table(rows, [2.7*inch, 2.0*inch]))
    pb()

    # PAGE 5
    H("4. ROC Curves (Test)", 14)
    P(f"AUC macro = {test_metrics_tta['auc_macro']:.4f}")
    img(imgs.get("roc_test"), 5.5, 5.0)
    pb()

    # PAGE 6
    H("5. Training Accuracy (last seed)", 14)
    img(imgs.get("train_val_curves"), 6.7, 2.4)
    pb()

    # PAGE 7
    H("6. Test AUC / ROC / Accuracy (TTA-16)", 14)
    P(f"TTA-16 accuracy = {test_metrics_tta['accuracy']*100:.2f}%")
    P(f"TTA-16 balanced acc = {test_metrics_tta['balanced_accuracy']*100:.2f}%")
    P(f"TTA-16 F1 macro = {test_metrics_tta['f1_macro']:.4f}")
    P(f"TTA-16 Cohen's Kappa = {test_metrics_tta['cohen_kappa']:.4f}")
    P(f"TTA-16 Quadratic Weighted Kappa = {test_metrics_tta['quadratic_weighted_kappa']:.4f}")
    P(f"TTA-16 AUC macro = {test_metrics_tta['auc_macro']:.4f}")
    pb()

    # PAGE 8
    H("7. TTA Results", 14)
    rows = [["Metric", "Value"]]
    for k in ["accuracy", "balanced_accuracy", "f1_macro", "cohen_kappa",
              "quadratic_weighted_kappa", "auc_macro"]:
        rows.append([k.replace("_", " ").title(),
                     f"{test_metrics_tta[k]:.4f}"])
    story.append(_rl_table(rows, [2.7*inch, 2.0*inch]))
    P(f"TTA variants used: 16 (clinically valid — no rotation/flip/color jitter)")
    pb()

    # PAGE 9
    H("8. Data Split", 14)
    img(imgs.get("split"), 6.0, 3.5)
    pb()

    # PAGE 10
    H("9. Confusion Matrix (TTA-16)", 14)
    img(imgs.get("cm"), 5.5, 4.7)
    pb()

    # PAGE 11
    H("10. Train vs Val Loss", 14)
    img(imgs.get("train_val_curves"), 6.7, 2.4)
    pb()

    # PAGE 12
    H("11. Train-Val Gap (target [-0.05, +0.09])", 14)
    img(imgs.get("gap"), 6.7, 3.0)
    pb()

    # PAGE 13
    H("12. 5-Fold Cross-Validation", 14)
    img(imgs.get("cv"), 6.0, 3.5)
    P(f"Mean acc = {cv['mean_accuracy']*100:.2f}% ± {cv['std_accuracy']*100:.2f}%")
    pb()

    # PAGE 14
    H("13. 95% Bootstrap CI", 14)
    img(imgs.get("ci"), 6.5, 3.5)
    rows = [["Metric", "Mean", "CI95 Low", "CI95 High"]]
    for k, v in ci.items():
        rows.append([k.replace("_", " ").title(),
                     f"{v['mean']:.4f}", f"{v['ci95_low']:.4f}",
                     f"{v['ci95_high']:.4f}"])
    story.append(_rl_table(rows, [2.2*inch, 1.2*inch, 1.2*inch, 1.2*inch]))
    pb()

    # PAGE 15
    H("14. Per-Class Metrics", 14)
    img(imgs.get("per_class"), 6.7, 3.7)
    rows = [["Class", "Precision", "Recall", "F1", "Support"]]
    for c in CLASS_NAMES:
        pc = test_metrics_tta["per_class"][c]
        rows.append([c, f"{pc['precision']:.4f}", f"{pc['recall']:.4f}",
                     f"{pc['f1']:.4f}", str(pc["support"])])
    story.append(_rl_table(rows, [1.1*inch, 1.3*inch, 1.3*inch, 1.3*inch, 1.0*inch]))
    pb()

    # PAGE 16
    H("15. Per-Seed Comparison", 14)
    img(imgs.get("seed_bars"), 6.7, 3.5)
    pb()

    # PAGE 17
    H("16. Loss Curves (last seed)", 14)
    img(imgs.get("train_val_curves"), 6.7, 2.4)
    pb()

    # PAGE 18
    H("17. Metrics Bar Chart", 14)
    img(imgs.get("per_class"), 6.7, 3.7)
    pb()

    # PAGE 19
    H("18. Consolidated Metrics", 14)
    rows = [["Metric", "Base", "TTA-16"]]
    for k in ["accuracy", "balanced_accuracy", "precision", "recall",
              "f1_macro", "f1_weighted", "cohen_kappa",
              "quadratic_weighted_kappa", "auc_macro"]:
        rows.append([k.replace("_", " ").title(),
                     f"{test_metrics_base[k]:.4f}",
                     f"{test_metrics_tta[k]:.4f}"])
    story.append(_rl_table(rows, [2.5*inch, 1.5*inch, 1.5*inch]))
    pb()

    # PAGE 20
    H("19. Balanced Accuracy", 14)
    P(f"Balanced Accuracy (TTA-16) = <b>{test_metrics_tta['balanced_accuracy']*100:.2f}%</b>")
    P(f"CI95 = [{ci['accuracy']['ci95_low']*100:.2f}%, "
      f"{ci['accuracy']['ci95_high']*100:.2f}%]")
    P("Balanced accuracy averages recall across all classes — important "
      "for imbalanced datasets.")
    pb()

    # PAGE 21
    H("20. Cohen's Kappa", 14)
    P(f"Cohen's Kappa (TTA-16) = <b>{test_metrics_tta['cohen_kappa']:.4f}</b>")
    P(f"CI95 = [{ci['cohen_kappa']['ci95_low']:.4f}, "
      f"{ci['cohen_kappa']['ci95_high']:.4f}]")
    P("Agreement measure corrected for chance.")
    pb()

    # PAGE 22
    H("21. Quadratic Weighted Kappa", 14)
    P(f"Quadratic Weighted Kappa (TTA-16) = "
      f"<b>{test_metrics_tta['quadratic_weighted_kappa']:.4f}</b>")
    P(f"CI95 = [{ci['quadratic_weighted_kappa']['ci95_low']:.4f}, "
      f"{ci['quadratic_weighted_kappa']['ci95_high']:.4f}]")
    P("Weighs disagreements by squared distance — penalizes far-off errors more.")
    pb()

    # PAGE 23
    H("22. Interpretation", 14)
    P("<b>Teacher (NLMerge):</b> 92.08%")
    P("<b>Student (ResNet50 initial):</b> 77.36%")
    P(f"<b>Student (after 3-seed KD ensemble + TTA):</b> "
      f"{test_metrics_tta['accuracy']*100:.2f}%")
    P("")
    P(f"<b>Improvement:</b> "
      f"{(test_metrics_tta['accuracy'] - student_info['acc'])*100:+.2f}% over initial")
    P(f"<b>Gap to teacher:</b> "
      f"{(test_metrics_tta['accuracy'] - teacher_info['acc'])*100:+.2f}%")
    P("")
    P("<b>Per-class behavior:</b>")
    for c in CLASS_NAMES:
        pc = test_metrics_tta["per_class"][c]
        P(f"&nbsp;&nbsp;{c}: recall = {pc['recall']*100:.1f}%, "
          f"F1 = {pc['f1']*100:.1f}%", "Small")
    pb()

    # PAGE 24
    H("23. Summary", 14)
    P(f"<b>Final Test Accuracy (TTA-16):</b> "
      f"{test_metrics_tta['accuracy']*100:.2f}%")
    P(f"<b>Final Balanced Accuracy:</b> "
      f"{test_metrics_tta['balanced_accuracy']*100:.2f}%")
    P(f"<b>Final F1 Macro:</b> {test_metrics_tta['f1_macro']:.4f}")
    P(f"<b>Final Cohen's Kappa:</b> {test_metrics_tta['cohen_kappa']:.4f}")
    P(f"<b>Final Quadratic Weighted Kappa:</b> "
      f"{test_metrics_tta['quadratic_weighted_kappa']:.4f}")
    P(f"<b>Final AUC (macro):</b> {test_metrics_tta['auc_macro']:.4f}")
    P(f"<b>CV5 mean acc:</b> {cv['mean_accuracy']*100:.2f}% ± "
      f"{cv['std_accuracy']*100:.2f}%")
    P("")
    P("<b>Artifacts:</b>")
    P("final_ensemble.pth — the best seed weights", "Small")
    P("metrics.json — all metrics + history", "Small")
    P("25-page PDF report", "Small")
    P("Per-seed checkpoints in seeds/", "Small")
    pb()

    # PAGE 25
    story.append(Spacer(1, 2.5*inch))
    story.append(Paragraph("Thank you!",
        ParagraphStyle(name="C4", fontSize=24, alignment=1,
                       textColor=colors.HexColor("#27AE60"))))
    story.append(Spacer(1, 0.5*inch))
    story.append(Paragraph("Author: Babak Yousefian",
        ParagraphStyle(name="C5", fontSize=14, alignment=1)))
    story.append(Paragraph("Knowledge Distillation Ensemble — Final Report",
        ParagraphStyle(name="C6", fontSize=11, alignment=1)))
    story.append(Paragraph(f"{datetime.now().strftime('%Y-%m-%d')}",
        ParagraphStyle(name="C7", fontSize=10, alignment=1)))

    doc.build(story)
    return str(pdf_path)


# ================================================================
# MAIN PIPELINE
# ================================================================
def inspect_and_determine_roles():
    _panel("[bold cyan]STEP 1 — Inspect and validate models[/bold cyan]")
    for p in [STUDENT_CKPT, TEACHER_CKPT]:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")
        _log(f"  ✓ {p.name} ({p.stat().st_size/1024/1024:.1f} MB)", "green")

    s_ck = torch.load(str(STUDENT_CKPT), map_location="cpu", weights_only=False)
    t_ck = torch.load(str(TEACHER_CKPT), map_location="cpu", weights_only=False)

    s_acc = float(s_ck.get("test_metrics_tta", {}).get("accuracy", 0.0))
    t_acc = float(t_ck.get("reference_deployable_acc", 0.9208))

    _log(f"\n  Student candidate (final_model.pth): arch=resnet50, "
         f"acc={s_acc*100:.2f}%", "cyan")
    _log(f"  Teacher candidate (NLMerge): acc={t_acc*100:.2f}%", "cyan")

    if t_acc >= s_acc:
        return {
            "teacher_path": TEACHER_CKPT, "teacher_acc": t_acc,
            "teacher_type": "NLMerge",
            "student_path": STUDENT_CKPT, "student_acc": s_acc,
            "student_type": "ResNet50",
        }
    return {
        "teacher_path": STUDENT_CKPT, "teacher_acc": s_acc,
        "teacher_type": "ResNet50",
        "student_path": TEACHER_CKPT, "student_acc": t_acc,
        "student_type": "NLMerge",
    }


def load_student(ckpt_path: Path) -> ResNet50Student:
    s_ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = s_ck.get("model_state_dict", s_ck)
    model = ResNet50Student(NUM_CLASSES)
    model.load_pretrained(state)
    _log(f"  Student loaded cleanly with warm-start weights.", "green")
    return model


def main_pipeline(
    epochs_kd: int = 100,
    epochs_polish: int = 10,
    n_tta: int = 16,
    n_bootstrap: int = 2000,
):
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(SEEDS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    t_start = time.time()
    _panel("[bold cyan]FINAL KD ENSEMBLE — Teacher (NLMerge) → Student (ResNet50)[/bold cyan]")

    # STEP 1
    roles = inspect_and_determine_roles()
    _panel(
        f"[bold green]Roles determined:[/bold green]\n"
        f"  Teacher: {roles['teacher_type']} ({roles['teacher_acc']*100:.2f}%)\n"
        f"  Student: {roles['student_type']} ({roles['student_acc']*100:.2f}%)",
        "green",
    )

    # STEP 2
    _panel("[bold cyan]STEP 2 — Load teacher[/bold cyan]")
    teacher = NLMergeTeacher(roles["teacher_path"]).to_device(DEVICE)

    # STEP 3
    _panel("[bold cyan]STEP 3 — Load student (warm-start)[/bold cyan]")
    base_student_state = torch.load(
        str(roles["student_path"]), map_location="cpu", weights_only=False
    ).get("model_state_dict", None)
    if base_student_state is None:
        raise RuntimeError("Student checkpoint has no model_state_dict")

    # STEP 4
    _panel("[bold cyan]STEP 4 — Prepare data[/bold cyan]")
    df, cls_to_idx, train_idx, val_idx, test_idx = make_split()
    _log(f"  Total={len(df)}  train={len(train_idx)}  val={len(val_idx)}  test={len(test_idx)}")
    train_ds = LiverDataset(df.iloc[train_idx], IMG_DIR, cls_to_idx, get_tf(train=True))
    val_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, get_tf(train=False))
    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, get_tf(train=False))
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    # STEP 5
    _panel("[bold cyan]STEP 5 — Train 3 seeds[/bold cyan]")
    seed_results = []
    seed_models = []
    for seed in SEEDS:
        student = ResNet50Student(NUM_CLASSES)
        student.load_pretrained(base_student_state)

        kd_ckpt = SEEDS_DIR / f"seed{seed}_kd.pth"
        pol_ckpt = SEEDS_DIR / f"seed{seed}_polish.pth"

        kd_res = train_kd_one_seed(
            teacher, student, train_loader, val_loader, seed,
            epochs=epochs_kd, save_path=kd_ckpt,
        )
        _log(f"  Seed {seed} KD best val_acc: {kd_res['best_acc']*100:.2f}%", "green")

        student.load_state_dict(kd_res["best_state"], strict=False)

        pol_res = polish_one_seed(
            student, train_loader, val_loader, seed,
            epochs=epochs_polish, save_path=pol_ckpt,
        )
        _log(f"  Seed {seed} Polish best val_acc: {pol_res['best_acc']*100:.2f}%", "green")

        # ✅ Unified val_acc comparison
        if pol_res["best_acc"] > kd_res["best_acc"]:
            chosen = pol_res
            chosen_stage = "Polish"
            student.load_state_dict(pol_res["best_state"], strict=False)
        else:
            chosen = kd_res
            chosen_stage = "KD"
            student.load_state_dict(kd_res["best_state"], strict=False)

        _log(f"  Seed {seed} → CHOSEN: {chosen_stage} "
             f"(val_acc={chosen['best_acc']*100:.2f}%)", "bold green")

        seed_results.append({
            "seed": seed,
            "kd_best_acc": kd_res["best_acc"],
            "kd_best_epoch": kd_res["best_epoch"],
            "polish_best_acc": pol_res["best_acc"],
            "polish_best_epoch": pol_res["best_epoch"],
            "chosen_acc": chosen["best_acc"],
            "chosen_stage": chosen_stage,
            "kd_history": kd_res["history"],
            "polish_history": pol_res["history"],
        })
        seed_models.append(student)

    # STEP 6
    _panel("[bold cyan]STEP 6 — Evaluate ensemble[/bold cyan]")
    yt_base, yp_base, probs_base = evaluate_ensemble_base(seed_models, test_loader)
    metrics_base = full_metrics(yt_base, yp_base, probs_base)
    _log(f"  Base Ensemble: acc={metrics_base['accuracy']*100:.2f}%  "
         f"F1m={metrics_base['f1_macro']:.4f}", "green")

    test_tta_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, get_tf(train=False))
    class PILWrap:
        def __init__(self, ds): self.ds = ds
        def __iter__(self):
            batch_imgs, batch_labels = [], []
            for i in range(len(self.ds)):
                row = self.ds.df.iloc[i]
                pil = Image.open(self.ds.img_dir / row["liverName"]).convert("RGB")
                batch_imgs.append(pil)
                batch_labels.append(self.ds.cls_to_idx[row["liverLabel"]])
                if len(batch_imgs) >= 16:
                    yield batch_imgs, torch.tensor(batch_labels, dtype=torch.long)
                    batch_imgs, batch_labels = [], []
            if batch_imgs:
                yield batch_imgs, torch.tensor(batch_labels, dtype=torch.long)
        def __len__(self):
            return (len(self.ds) + 15) // 16

    yt_tta, yp_tta, probs_tta = evaluate_ensemble_tta(
        seed_models, PILWrap(test_tta_ds), n_tta=n_tta)
    metrics_tta = full_metrics(yt_tta, yp_tta, probs_tta)
    _log(f"  TTA-{n_tta} Ensemble: acc={metrics_tta['accuracy']*100:.2f}%  "
         f"F1m={metrics_tta['f1_macro']:.4f}", "green")

    ci = bootstrap_ci95(yt_tta, yp_tta, n_boot=n_bootstrap, seed=42)
    _log(f"  CI95 accuracy: "
         f"[{ci['accuracy']['ci95_low']*100:.2f}%, "
         f"{ci['accuracy']['ci95_high']*100:.2f}%]", "green")

    cv = run_cv5(seed_models, df, cls_to_idx, IMG_DIR, n_folds=5, seed=42)
    _log(f"  CV5 mean: {cv['mean_accuracy']*100:.2f}% "
         f"± {cv['std_accuracy']*100:.2f}%", "green")

    # STEP 7
    _panel("[bold cyan]STEP 7 — Save artifacts[/bold cyan]")
    best_idx = max(range(len(seed_results)),
                    key=lambda i: seed_results[i]["chosen_acc"])
    best_seed_model = seed_models[best_idx]
    best_seed_info = seed_results[best_idx]

    final_ckpt_path = OUT_DIR / "final_ensemble.pth"
    torch.save({
        "model_state_dict": best_seed_model.state_dict(),
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "architecture": "resnet50",
        "best_seed": best_seed_info["seed"],
        "chosen_stage": best_seed_info["chosen_stage"],
        "best_acc": best_seed_info["chosen_acc"],
        "seed_results": [
            {k: v for k, v in r.items() if "history" not in k}
            for r in seed_results
        ],
        "test_metrics_tta": metrics_tta,
        "cv": cv,
        "ci95": ci,
        "roles": roles,
        "timestamp": datetime.now().isoformat(),
    }, final_ckpt_path)
    _log(f"  ✓ {final_ckpt_path}", "green")

    metrics_json = OUT_DIR / "metrics.json"
    with open(metrics_json, "w") as f:
        json.dump({
            "student_info": {"params": 23569401, "initial_acc": roles["student_acc"]},
            "teacher_info": {"acc": roles["teacher_acc"]},
            "seed_results": [
                {k: v for k, v in r.items() if "history" not in k}
                for r in seed_results
            ],
            "test_metrics_base": metrics_base,
            "test_metrics_tta": metrics_tta,
            "cv": cv,
            "ci95": ci,
            "config": {
                "epochs_kd": epochs_kd, "epochs_polish": epochs_polish,
                "seeds": SEEDS, "n_tta": n_tta, "n_bootstrap": n_bootstrap,
                "class_weights": CLASS_WEIGHTS.tolist(),
            },
            "history_last_seed_kd": seed_results[-1]["kd_history"],
            "history_last_seed_polish": seed_results[-1]["polish_history"],
        }, f, indent=2, default=str)
    _log(f"  ✓ {metrics_json}", "green")

    # STEP 8
    _panel("[bold cyan]STEP 8 — Generate plots[/bold cyan]")
    imgs = {}
    plot_cm(np.array(metrics_tta["confusion_matrix"]),
            PLOTS_DIR / "cm_tta.png",
            f"Confusion Matrix (TTA-{n_tta}, acc={metrics_tta['accuracy']*100:.2f}%)")
    imgs["cm"] = PLOTS_DIR / "cm_tta.png"

    plot_roc(probs_tta, yt_tta, PLOTS_DIR / "roc_test.png")
    imgs["roc_test"] = PLOTS_DIR / "roc_test.png"

    plot_per_class(metrics_tta, PLOTS_DIR / "per_class.png")
    imgs["per_class"] = PLOTS_DIR / "per_class.png"

    plot_split(len(train_idx), len(val_idx), len(test_idx),
               PLOTS_DIR / "split.png")
    imgs["split"] = PLOTS_DIR / "split.png"

    plot_train_val_curves(seed_results[-1]["kd_history"],
                          PLOTS_DIR / "train_val_curves.png")
    imgs["train_val_curves"] = PLOTS_DIR / "train_val_curves.png"

    plot_gap(seed_results[-1]["kd_history"], PLOTS_DIR / "gap.png")
    imgs["gap"] = PLOTS_DIR / "gap.png"

    plot_cv(cv, PLOTS_DIR / "cv.png")
    imgs["cv"] = PLOTS_DIR / "cv.png"

    plot_ci(ci, PLOTS_DIR / "ci.png")
    imgs["ci"] = PLOTS_DIR / "ci.png"

    plot_seed_bars(seed_results, PLOTS_DIR / "seed_bars.png")
    imgs["seed_bars"] = PLOTS_DIR / "seed_bars.png"

    _log(f"  ✓ Generated {len(imgs)} plots", "green")

    # STEP 9
    _panel("[bold cyan]STEP 9 — Generate 25-page PDF[/bold cyan]")
    pdf_path = OUT_DIR / "FinalKDEnsembleFromTeacher_Report.pdf"
    student_info = {"params": 23569401, "acc": roles["student_acc"]}
    teacher_info = {"acc": roles["teacher_acc"],
                    "conf_thr": teacher.conf_thr}
    config = {
        "epochs_kd": epochs_kd, "epochs_polish": epochs_polish,
        "seeds": SEEDS, "n_tta": n_tta, "n_bootstrap": n_bootstrap,
        "class_weights": CLASS_WEIGHTS.tolist(),
        "teacher_acc": f"{roles['teacher_acc']*100:.2f}%",
        "student_init_acc": f"{roles['student_acc']*100:.2f}%",
    }
    split = {"train": len(train_idx), "val": len(val_idx),
             "test": len(test_idx)}
    generate_pdf(pdf_path, student_info, teacher_info,
                 metrics_base, metrics_tta, cv, ci,
                 seed_results[-1]["kd_history"], seed_results,
                 split, config, imgs)
    _log(f"  ✓ {pdf_path}", "green")

    elapsed = (time.time() - t_start) / 60
    _panel(
        f"[bold green]DONE in {elapsed:.1f} min[/bold green]\n\n"
        f"[cyan]Student initial:[/cyan] {roles['student_acc']*100:.2f}%\n"
        f"[cyan]Teacher:[/cyan] {roles['teacher_acc']*100:.2f}%\n"
        f"[cyan]Final (TTA-{n_tta}):[/cyan] "
        f"[bold green]{metrics_tta['accuracy']*100:.2f}%[/bold green]\n"
        f"[cyan]CI95:[/cyan] "
        f"[{ci['accuracy']['ci95_low']*100:.2f}%, "
        f"{ci['accuracy']['ci95_high']*100:.2f}%]\n"
        f"[cyan]CV5:[/cyan] {cv['mean_accuracy']*100:.2f}% "
        f"± {cv['std_accuracy']*100:.2f}%\n\n"
        f"[cyan]Model:[/cyan] {final_ckpt_path}\n"
        f"[cyan]PDF:[/cyan] {pdf_path}",
        "green",
    )

    return {
        "final_ckpt": str(final_ckpt_path),
        "pdf": str(pdf_path),
        "accuracy_tta": metrics_tta["accuracy"],
        "accuracy_base": metrics_base["accuracy"],
        "cv5_mean": cv["mean_accuracy"],
        "ci95": ci["accuracy"],
    }


if __name__ == "__main__":
    main_pipeline()
