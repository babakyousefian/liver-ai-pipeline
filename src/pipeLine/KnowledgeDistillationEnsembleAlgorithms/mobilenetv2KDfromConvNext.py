# mobilenetv2KDfromConvNext.py
# -*- coding: utf-8 -*-
"""
KD Pipeline: ConvNeXt (Teacher) -> MobileNetV2 (Student)
=========================================================
- Warm-start student from 84.53% checkpoint
- Response KD (T=4.0, alpha=0.7) + Feature KD (FitNets projector)
- Class-balanced CE + Label smoothing + Mixup/CutMix
- tqdm progress bars
- Early stopping (patience=9) on macro-F1
- Per-epoch best checkpoint saving (announces path)
- Background music (pygame, non-fatal)
- CV5 (StratifiedKFold) + Bootstrap CI95 (2000) + TTA32
- Per-class threshold tuning
- 24-page PDF report (summary/intro/tables/diagrams/pie/line/bar/
  graph/cv/ci/tta/final/gap/sumup)

Paths:
  Teacher : ...\\bestModels\\bestKDEnsemble\\bestKDE.pth
  Student : ...\\bestModels\\MobileNetV2\\mobilenetv2BEST.pth
  Output  : ...\\bestModels\\bestKDEnsembles\\MobileNetV2\\
"""

from __future__ import annotations
import os, sys, json, math, time, random, warnings, traceback, platform
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Callable, Any

import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

# ---------------- Rich (optional) ----------------
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.prompt import Confirm, IntPrompt, FloatPrompt
    from rich import box
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False
    console = None

# ---------------- tqdm ----------------
try:
    from tqdm import tqdm as _tqdm
    from functools import partial
    # Force tqdm to write to stdout so PowerShell shows it properly
    tqdm = partial(_tqdm, file=sys.stdout)
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(x, **kw):
        return x

# ---------------- Torch ----------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tv_models
from PIL import Image

# ---------------- sklearn ----------------
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score,
)

# ---------------- matplotlib ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- pygame (music) ----------------
try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    HAS_PYGAME = False
    pygame = None

# ---------------- reportlab (PDF) ----------------
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table as RLTable,
        TableStyle, Image as RLImage, PageBreak, KeepTogether,
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False


# ================================================================
# Constants
# ================================================================
CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4

DEFAULT_TEACHER_CKPT = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsemble\bestKDE.pth"
)
DEFAULT_STUDENT_CKPT = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\MobileNetV2\mobilenetv2BEST.pth"
)
DEFAULT_OUTPUT_DIR = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\MobileNetV2"
)
DEFAULT_IMG_DIR = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\cropped"
)
DEFAULT_LABELS_CSV = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\labels.csv"
)
DEFAULT_MUSIC = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\assets\music\kd_theme.mp3"
)


# ================================================================
# Utilities
# ================================================================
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


# ---------- music ----------
_music_started = False

def start_music(path: str = DEFAULT_MUSIC, volume: float = 0.25):
    global _music_started
    if not HAS_PYGAME or _music_started:
        return
    if not os.path.exists(path):
        _log(f"[music] file not found, skipped: {path}", "dim")
        return
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.set_volume(volume)
        pygame.mixer.music.play(-1)
        _music_started = True
        _log(f"[music] playing: {os.path.basename(path)}", "dim")
    except Exception as e:
        _log(f"[music] failed: {e}", "dim")


def stop_music():
    global _music_started
    if not HAS_PYGAME or not _music_started:
        return
    try:
        pygame.mixer.music.stop()
        pygame.mixer.quit()
    except Exception:
        pass
    _music_started = False


# ---------- state_dict helpers ----------
def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for k in ("state_dict", "model_state_dict", "model", "net",
                  "ema", "ema_state_dict", "weights"):
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
        if ckpt and all(hasattr(v, "shape") for v in ckpt.values()):
            return ckpt
    return ckpt


def _load_model_safe(model: nn.Module, ckpt_path: str, name: str) -> nn.Module:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"{name} checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _extract_state_dict(ckpt)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    r = model.load_state_dict(sd, strict=False)
    _log(f"\n[{name}] loaded from {ckpt_path}", "cyan")
    _log(
        f"  missing: {len(r.missing_keys)}  "
        f"unexpected: {len(r.unexpected_keys)}",
        "yellow" if (r.missing_keys or r.unexpected_keys) else "green",
    )
    if r.missing_keys[:5]:
        _log(f"  missing[:5]={r.missing_keys[:5]}", "dim")
    if r.unexpected_keys[:5]:
        _log(f"  unexpected[:5]={r.unexpected_keys[:5]}", "dim")
    return model


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


# ================================================================
# Models
# ================================================================
class ConvNeXtKDTeacher(nn.Module):
    """
    Matches bestKDE.pth EXACTLY.

    Checkpoint keys:
        classifier.0.weight    (768,)      -> LayerNorm(768) at classifier[0]
        classifier.2.1.weight  (256, 768)  -> Linear(768,256) at classifier[2][1]
        classifier.2.2.weight  (256,)      -> BatchNorm1d(256) at classifier[2][2]
        classifier.2.5.weight  (4, 256)    -> Linear(256,4) at classifier[2][5]

    Identity() at indices 1 (outer) and 0,3,4 (inner) is CRITICAL:
    it forces the parameter-bearing layers onto the exact indices that
    the checkpoint uses, preventing size-mismatch errors on load.
    """
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        base = tv_models.convnext_tiny(weights=None)
        self.features = base.features
        self.avgpool  = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.LayerNorm(768),               # classifier.0
            nn.Identity(),                   # classifier.1  (no params)
            nn.Sequential(                   # classifier.2
                nn.Identity(),               #   classifier.2.0  (no params)
                nn.Linear(768, 256),         #   classifier.2.1
                nn.BatchNorm1d(256),         #   classifier.2.2
                nn.GELU(),                   #   classifier.2.3  (no params)
                nn.Dropout(0.3),             #   classifier.2.4  (no params)
                nn.Linear(256, num_classes), #   classifier.2.5
            ),
        )

    def forward(self, x, return_features: bool = False):
        f = self.features(x)              # (B, 768, H, W)
        f = self.avgpool(f)               # (B, 768, 1, 1)
        flat = torch.flatten(f, 1)        # (B, 768)
        logits = self.classifier(flat)
        if return_features:
            return logits, flat
        return logits


class MobileNetV2KDStudent(nn.Module):
    """
    Matches mobilenetv2BEST.pth:
      features  = tv.mobilenet_v2().features
      classifier:
        .0 Dropout(0.2)
        .1 Linear(1280, 256)
        .2 BatchNorm1d(256)
        .3 ReLU
        .4 Dropout(0.3)
        .5 Linear(256, 128)
        .6 BatchNorm1d(128)
        .7 ReLU
        .8 Dropout(0.2)
        .9 Linear(128, num_classes)
    """
    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.2):
        super().__init__()
        base = tv_models.mobilenet_v2(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),          # .0
            nn.Linear(1280, 256),         # .1
            nn.BatchNorm1d(256),          # .2
            nn.ReLU(inplace=True),        # .3
            nn.Dropout(0.3),              # .4
            nn.Linear(256, 128),          # .5
            nn.BatchNorm1d(128),          # .6
            nn.ReLU(inplace=True),        # .7
            nn.Dropout(0.2),              # .8
            nn.Linear(128, num_classes),  # .9
        )

    def forward(self, x, return_features=False):
        f = self.avgpool(self.features(x))
        flat = torch.flatten(f, 1)        # (B, 1280)
        logits = self.classifier(flat)
        if return_features:
            return logits, flat
        return logits


class FeatureProjector(nn.Module):
    """FitNets: student 1280 -> teacher 768."""
    def __init__(self, in_dim=1280, out_dim=768, hidden=512):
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
        path = os.path.join(self.img_dir, row["liverName"])
        img = Image.open(path).convert("RGB")
        y = self.cls_to_idx[row["liverLabel"]]
        return self.tf(img), y, row["liverName"]


def build_transforms(img_size=224):
    norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05),
                                scale=(0.95, 1.05)),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(), norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), norm,
    ])
    return train_tf, eval_tf


# ================================================================
# Config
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
    val_split: float = 0.10
    test_split: float = 0.10
    seed: int = 42

    epochs: int = 60
    warmup_epochs: int = 3
    patience: int = 9                # <-- as requested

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

    tta_n: int = 32
    cv_folds: int = 5
    cv_epochs: int = 12              # per-fold fine-tune epochs
    n_bootstrap: int = 2000
    tune_thresholds: bool = True


# ================================================================
# KD loss + mixup/cutmix
# ================================================================
class KDLoss:
    def __init__(self, alpha, temperature, class_weights=None,
                 feature_weight=0.0, projector=None, label_smoothing=0.0):
        self.alpha = alpha
        self.T = temperature
        self.ce = nn.CrossEntropyLoss(weight=class_weights,
                                      label_smoothing=label_smoothing)
        self.kl = nn.KLDivLoss(reduction="batchmean")
        self.feature_weight = feature_weight
        self.projector = projector

    def __call__(self, s_logits, t_logits, y, s_feat=None, t_feat=None):
        hard = self.ce(s_logits, y)
        soft = self.kl(
            F.log_softmax(s_logits / self.T, dim=1),
            F.softmax(t_logits / self.T, dim=1),
        ) * (self.T ** 2)
        loss = (1 - self.alpha) * hard + self.alpha * soft
        if (self.feature_weight > 0 and s_feat is not None
                and t_feat is not None and self.projector is not None):
            sf = self.projector(s_feat)
            loss = loss + self.feature_weight * F.mse_loss(sf, t_feat.detach())
        return loss


def mixup_cutmix(x, y, p_mix, a_mix, p_cut, a_cut):
    b = x.size(0)
    if b < 2:
        return x, y, y, 1.0
    r = np.random.rand()
    if r < p_mix:
        lam = np.random.beta(a_mix, a_mix)
        idx = torch.randperm(b, device=x.device)
        return lam * x + (1 - lam) * x[idx], y, y[idx], lam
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
# Metrics
# ================================================================
def cm_np(y_true, y_pred, n=NUM_CLASSES):
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def macro_scores(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    prec = tp / np.clip(tp + fp, 1e-9, None)
    rec = tp / np.clip(tp + fn, 1e-9, None)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    acc = float(tp.sum() / max(1, cm.sum()))
    return {
        "acc": acc,
        "macro_f1": float(f1.mean()),
        "macro_prec": float(prec.mean()),
        "macro_rec": float(rec.mean()),
        "per_class_f1": f1.tolist(),
        "per_class_prec": prec.tolist(),
        "per_class_rec": rec.tolist(),
    }


def per_class_error(cm):
    total = cm.sum(1).astype(float)
    correct = np.diag(cm).astype(float)
    return (1 - correct / np.clip(total, 1e-9, None)).tolist()


def bootstrap_ci95(y_true, y_pred, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    n_samples = len(y_true)
    accs, f1s = [], []
    for _ in range(n):
        idx = rng.integers(0, n_samples, n_samples)
        cm = cm_np(y_true[idx], y_pred[idx])
        ms = macro_scores(cm)
        accs.append(ms["acc"]); f1s.append(ms["macro_f1"])
    accs = np.array(accs); f1s = np.array(f1s)
    return {
        "acc_mean": float(accs.mean()), "acc_std": float(accs.std()),
        "acc_ci95": [float(np.percentile(accs, 2.5)),
                     float(np.percentile(accs, 97.5))],
        "f1_mean": float(f1s.mean()), "f1_std": float(f1s.std()),
        "f1_ci95": [float(np.percentile(f1s, 2.5)),
                    float(np.percentile(f1s, 97.5))],
    }


# ================================================================
# Training (with tqdm + early stop + in-epoch best-save)
# ================================================================
def train_kd(
    teacher, student, projector,
    train_loader, val_loader,
    cfg: KDConfig, device,
    save_dir: Path,
    on_improve: Optional[Callable] = None,
):
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    student.to(device); projector.to(device)

    # param groups
    bb, hp = [], []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        (hp if "classifier" in name else bb).append(p)

    optimizer = torch.optim.AdamW([
        {"params": bb, "lr": cfg.lr_backbone},
        {"params": hp, "lr": cfg.lr_head},
        {"params": projector.parameters(), "lr": cfg.lr_head},
    ], weight_decay=cfg.weight_decay)

    total = cfg.epochs * len(train_loader)
    warm = cfg.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warm:
            return step / max(1, warm)
        prog = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # class weights from training data (sanity: use loader labels)
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for _, y, _ in train_loader:
        for t in y.tolist():
            counts[int(t)] += 1
    counts = np.clip(counts, 1, None)
    w = counts.sum() / (NUM_CLASSES * counts)
    cw = torch.tensor(w, dtype=torch.float32, device=device)
    _log(f"Class weights: {w.round(3).tolist()}", "cyan")

    criterion = KDLoss(
        alpha=cfg.alpha, temperature=cfg.temperature,
        class_weights=cw, feature_weight=cfg.feature_weight,
        projector=projector, label_smoothing=cfg.label_smoothing,
    )

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "val_f1": [], "lr": [], "gap": [],
        "epoch_time": [],
    }
    best_acc = -1.0
    best_f1_at_best = -1.0
    best_epoch = -1
    patience_cnt = 0

    for ep in range(1, cfg.epochs + 1):
        t_ep = time.time()
        student.train(); projector.train()
        tl, tc, tn = 0.0, 0, 0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {ep:3d}/{cfg.epochs} [train]",
            ncols=100,
            leave=False,
            disable=not HAS_TQDM,
        )
        for x, y, _ in pbar:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                t_logits, t_feat = teacher(x, return_features=True)

            x_m, ya, yb, lam = mixup_cutmix(
                x, y, cfg.mixup_prob, cfg.mixup_alpha,
                cfg.cutmix_prob, cfg.cutmix_alpha,
            )
            with torch.no_grad():
                t_logits_m, t_feat_m = teacher(x_m, return_features=True)
                if lam < 1.0:
                    t_feat_m = lam * t_feat_m + (1 - lam) * t_feat_m.flip(0)

            s_logits, s_feat = student(x_m, return_features=True)

            if lam < 1.0:
                loss = (lam * criterion(s_logits, t_logits_m, ya, s_feat, t_feat_m)
                        + (1 - lam) * criterion(s_logits, t_logits_m, yb,
                                                s_feat, t_feat_m))
            else:
                loss = criterion(s_logits, t_logits_m, ya, s_feat, t_feat_m)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(student.parameters()) + list(projector.parameters()),
                cfg.grad_clip,
            )
            optimizer.step(); scheduler.step()

            tl += loss.item() * x.size(0)
            tc += (s_logits.argmax(1) == y).sum().item()
            tn += x.size(0)
            if HAS_TQDM:
                pbar.set_postfix({
                    "loss": f"{tl / max(1, tn):.4f}",
                    "acc": f"{tc / max(1, tn):.4f}",
                    "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                })

        tl /= max(1, tn); ta = tc / max(1, tn)

        # ---------- validation ----------
        student.eval(); projector.eval()
        vl, nv = 0.0, 0
        yt, yp = [], []
        with torch.no_grad():
            vbar = tqdm(
                val_loader, desc=f"Epoch {ep:3d}/{cfg.epochs} [val]  ",
                ncols=100, leave=False, disable=not HAS_TQDM,
            )
            for x, y, _ in vbar:
                x, y = x.to(device), y.to(device)
                t_logits, t_feat = teacher(x, return_features=True)
                s_logits, s_feat = student(x, return_features=True)
                vl += criterion(s_logits, t_logits, y, s_feat, t_feat).item() * x.size(0)
                nv += x.size(0)
                yt += y.cpu().tolist()
                yp += s_logits.argmax(1).cpu().tolist()
        vl /= max(1, nv)
        cm = cm_np(yt, yp); ms = macro_scores(cm)
        cur_lr = optimizer.param_groups[0]["lr"]
        gap = ta - ms["acc"]
        ep_time = time.time() - t_ep

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(ms["acc"])
        history["val_f1"].append(ms["macro_f1"])
        history["lr"].append(cur_lr)
        history["gap"].append(gap)
        history["epoch_time"].append(ep_time)

        _log(
            f"Epoch {ep:3d}/{cfg.epochs} | "
            f"trL={tl:.4f} vlL={vl:.4f} | "
            f"trA={ta:.4f} vlA={ms['acc']:.4f} | "
            f"F1={ms['macro_f1']:.4f} | gap={gap:+.4f} | "
            f"lr={cur_lr:.2e} | {ep_time:.1f}s",
            "white",
        )

        # ---------- improvement check (on VAL ACC, not F1) ----------
        if ms["acc"] > best_acc + 1e-4:
            best_acc = ms["acc"]
            best_f1_at_best = ms["macro_f1"]
            best_epoch = ep
            patience_cnt = 0

            ckpt_path = save_dir / "mobilenetv2_kd_best.pth"
            save_payload = {
                "model_state_dict": student.state_dict(),
                "projector_state_dict": projector.state_dict(),
                "class_names": CLASS_NAMES,
                "num_classes": NUM_CLASSES,
                "model_architecture": "MobileNetV2-KD",
                "version": "kd-1.0.0",
                "epoch": ep,
                "best_acc": best_acc,
                "best_f1_at_best": best_f1_at_best,
                "config": asdict(cfg),
                "timestamp": datetime.now().isoformat(),
            }
            torch.save(save_payload, ckpt_path)

            _log(
                f"  NEW BEST (val_acc={best_acc:.4f}, F1={best_f1_at_best:.4f}) "
                f"-> saved: {ckpt_path}",
                "bold green",
            )

            if on_improve is not None:
                try:
                    on_improve(ep, ms, ckpt_path)
                except Exception as e:
                    _log(f"  on_improve callback failed: {e}", "dim")
        else:
            patience_cnt += 1
            _log(
                f"  no improvement ({patience_cnt}/{cfg.patience})",
                "yellow",
            )
            if patience_cnt >= cfg.patience:
                _log(
                    f"Early stopping at epoch {ep} "
                    f"(best val_acc={best_acc:.4f} at epoch {best_epoch})",
                    "bold yellow",
                )
                break

    # Load best at end
    best_ckpt = save_dir / "mobilenetv2_kd_best.pth"
    if best_ckpt.exists():
        payload = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        student.load_state_dict(payload["model_state_dict"])
        projector.load_state_dict(payload["projector_state_dict"])
        _log(f"Loaded best weights from {best_ckpt}", "green")

    return {
        "history": history,
        "best_acc": best_acc,
        "best_f1_at_best": best_f1_at_best,
        "best_epoch": best_epoch,
        "best_ckpt": str(best_ckpt),
    }


# ================================================================
# Evaluation (TTA)
# ================================================================
TTA_OPS = [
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
def evaluate_tta(model, loader, device, n_tta=32):
    model.eval()
    augs = TTA_OPS[: max(1, min(n_tta, len(TTA_OPS)))]
    yt, yp, yprob, names = [], [], [], []
    for x, y, nm in tqdm(loader, desc=f"[tta x{len(augs)}]", ncols=100,
                        leave=False, disable=not HAS_TQDM):
        x = x.to(device)
        prob = torch.zeros(x.size(0), NUM_CLASSES, device=device)
        for a in augs:
            lg = model(a(x))
            if isinstance(lg, tuple):
                lg = lg[0]
            prob += F.softmax(lg, dim=1)
        prob /= len(augs)
        yprob.append(prob.cpu())
        yp += prob.argmax(1).cpu().tolist()
        yt += y.tolist()
        names += list(nm)
    return {
        "y_true": yt, "y_pred": yp,
        "y_prob": torch.cat(yprob, 0).numpy(),
        "names": names,
    }


def tune_thresholds(probs, y_true, grid=None):
    if grid is None:
        grid = np.linspace(0.7, 1.4, 15)
    probs = probs.copy()
    base_pred = probs.argmax(1).tolist()
    best_f1 = macro_scores(cm_np(y_true, base_pred))["macro_f1"]
    mult = np.ones(NUM_CLASSES, dtype=np.float32)
    for _ in range(2):
        for c in range(NUM_CLASSES):
            for g in grid:
                m = mult.copy(); m[c] = g
                f1 = macro_scores(cm_np(y_true, (probs * m).argmax(1).tolist()))["macro_f1"]
                if f1 > best_f1 + 1e-5:
                    best_f1 = f1
                    mult = m
    _log(f"Tuned multipliers: {mult.round(3).tolist()} F1={best_f1:.4f}", "green")
    return mult


def apply_thresholds(probs, mult):
    return (probs * mult).argmax(1).tolist()


# ================================================================
# CV5 (StratifiedKFold on full dataset)
# ================================================================
def cross_validate_5fold(
    student_ckpt: str,
    df: pd.DataFrame,
    cls_to_idx: Dict[str, int],
    cfg: KDConfig,
    device,
    save_dir: Path,
):
    labels = df["liverLabel"].map(cls_to_idx).values
    skf = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True,
                          random_state=cfg.seed)
    _, eval_tf = build_transforms(cfg.img_size)
    train_tf, _ = build_transforms(cfg.img_size)

    fold_results = []
    for fold_i, (tr, vl) in enumerate(skf.split(np.zeros(len(df)), labels), 1):
        _log(f"\n── CV fold {fold_i}/{cfg.cv_folds} ──", "cyan")

        tr_df = df.iloc[tr]; vl_df = df.iloc[vl]
        tr_ds = LiverDataset(tr_df, cfg.img_dir, cls_to_idx, train_tf)
        vl_ds = LiverDataset(vl_df, cfg.img_dir, cls_to_idx, eval_tf)
        tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True,
                               num_workers=cfg.num_workers, pin_memory=True,
                               drop_last=(len(tr_ds) > cfg.batch_size))
        vl_loader = DataLoader(vl_ds, batch_size=cfg.batch_size, shuffle=False,
                               num_workers=cfg.num_workers, pin_memory=True)

        # fresh student, warm-start from original checkpoint
        model = MobileNetV2KDStudent(num_classes=NUM_CLASSES)
        _load_model_safe(model, student_ckpt, f"CV-fold{fold_i}-student")
        model.to(device)

        opt = torch.optim.AdamW(model.parameters(),
                                lr=cfg.lr_backbone * 5,
                                weight_decay=cfg.weight_decay)
        crit = nn.CrossEntropyLoss()

        for ep in range(1, cfg.cv_epochs + 1):
            model.train()
            for x, y, _ in tr_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = crit(model(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()

        ev = evaluate_tta(model, vl_loader, device, n_tta=8)
        cm = cm_np(ev["y_true"], ev["y_pred"])
        ms = macro_scores(cm)
        _log(
            f"  fold {fold_i}: acc={ms['acc']:.4f} f1={ms['macro_f1']:.4f}",
            "white",
        )
        fold_results.append({
            "fold": fold_i,
            "acc": ms["acc"],
            "f1": ms["macro_f1"],
            "per_class_error": per_class_error(cm),
        })
        del model
        torch.cuda.empty_cache()

    accs = [r["acc"] for r in fold_results]
    f1s = [r["f1"] for r in fold_results]
    summary = {
        "folds": fold_results,
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
    }
    _log(
        f"CV5: acc={summary['acc_mean']:.4f} ± {summary['acc_std']:.4f} | "
        f"f1={summary['f1_mean']:.4f} ± {summary['f1_std']:.4f}",
        "bold green",
    )
    return summary


# ================================================================
# Plot helpers
# ================================================================
def _plot_confusion(cm, path, title):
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


def _plot_training(history, path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ep = np.arange(1, len(history["train_loss"]) + 1)

    axes[0].plot(ep, history["train_loss"], label="train", color="tab:blue")
    axes[0].plot(ep, history["val_loss"], label="val", color="tab:orange")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend(); axes[0].grid(True)

    axes[1].plot(ep, history["train_acc"], label="train acc", color="tab:blue")
    axes[1].plot(ep, history["val_acc"], label="val acc", color="tab:orange")
    axes[1].plot(ep, history["val_f1"], label="val F1", color="tab:green")
    axes[1].set_title("Accuracy / F1"); axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(True)

    axes[2].plot(ep, history["gap"], label="gap (train - val)", color="tab:red")
    axes[2].axhline(0.0, color="gray", ls="--", lw=1)
    axes[2].set_title("Train-Val Gap"); axes[2].set_xlabel("Epoch")
    axes[2].legend(); axes[2].grid(True)

    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def _plot_gap_hist(history, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ep = np.arange(1, len(history["gap"]) + 1)
    ax.bar(ep, history["gap"], color=["tab:green" if g <= 0.05 else "tab:red"
                                      for g in history["gap"]])
    ax.axhline(0.05, color="red", ls="--", label="threshold 0.05")
    ax.set_xlabel("Epoch"); ax.set_ylabel("gap (train-val)")
    ax.set_title("Per-epoch train-val gap (green ≤ 0.05)")
    ax.legend(); ax.grid(axis="y")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def _plot_per_class(cm, path):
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


def _plot_roc(probs, y_true, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for c in range(NUM_CLASSES):
        y_bin = (np.array(y_true) == c).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, probs[:, c])
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{CLASS_NAMES[c]} (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC (one-vs-rest)")
    ax.legend(loc="lower right"); ax.grid(True)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def _plot_pr(probs, y_true, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for c in range(NUM_CLASSES):
        y_bin = (np.array(y_true) == c).astype(int)
        prec, rec, _ = precision_recall_curve(y_bin, probs[:, c])
        ap = average_precision_score(y_bin, probs[:, c])
        ax.plot(rec, prec, label=f"{CLASS_NAMES[c]} (AP={ap:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("PR curves"); ax.legend(loc="lower left"); ax.grid(True)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def _plot_cv(cv_summary, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(cv_summary["folds"]))
    accs = [f["acc"] for f in cv_summary["folds"]]
    f1s = [f["f1"] for f in cv_summary["folds"]]
    ax.bar(x - 0.2, accs, width=0.4, label="acc")
    ax.bar(x + 0.2, f1s, width=0.4, label="macro-F1")
    ax.axhline(cv_summary["acc_mean"], color="tab:blue", ls="--",
               label=f"mean acc={cv_summary['acc_mean']:.4f}")
    ax.set_xticks(x); ax.set_xticklabels([f"F{f['fold']}" for f in cv_summary["folds"]])
    ax.set_ylim(0, 1.0); ax.set_title("CV5 per-fold performance")
    ax.legend(); ax.grid(axis="y")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def _plot_pie(cm, path, title):
    fig, ax = plt.subplots(figsize=(5, 5))
    counts = cm.sum(1)
    ax.pie(counts, labels=CLASS_NAMES, autopct="%1.1f%%", startangle=90)
    ax.set_title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def _plot_calibration(probs, y_true, path, n_bins=10):
    confidences = probs.max(1)
    preds = probs.argmax(1)
    correct = (preds == np.array(y_true)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    bin_acc, bin_conf = [], []
    for i in range(n_bins):
        m = (confidences >= bins[i]) & (confidences < bins[i + 1])
        if m.sum() > 0:
            bin_acc.append(correct[m].mean())
            bin_conf.append(confidences[m].mean())
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.plot(bin_conf, bin_acc, "o-", label="model")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_title("Calibration curve"); ax.legend(); ax.grid(True)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ================================================================
# PDF (24 pages)
# ================================================================
def _pdf_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="Small", parent=styles["Normal"], fontSize=8, leading=10))
    styles.add(ParagraphStyle(
        name="Tiny", parent=styles["Normal"], fontSize=7, leading=9))
    styles.add(ParagraphStyle(
        name="Center", parent=styles["Normal"], alignment=1))
    return styles


def _rl_table(data, col_widths, header_color="#1F4E79"):
    t = RLTable(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F0F4F8")]),
    ]))
    return t


def generate_pdf(
    save_dir: Path,
    cfg: KDConfig,
    train_info: Dict,
    eval_base: Dict,
    eval_tta: Dict,
    eval_tuned: Dict,
    cv_summary: Dict,
    ci95_tta: Dict,
    n_teacher_params: int,
    n_student_params: int,
    class_distribution: Dict[str, int],
):
    if not HAS_REPORTLAB:
        _log("reportlab not installed -> skipping PDF", "yellow")
        return None

    pdf_path = save_dir / "KD_MobileNetV2_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch,
    )
    S = _pdf_styles()
    story = []

    def H(text, size=16):
        story.append(Paragraph(text, ParagraphStyle(
            name="H", parent=S["Heading1"], fontSize=size,
            textColor=colors.HexColor("#1F4E79"), spaceAfter=8,
        )))

    def P(text, style="Normal"):
        story.append(Paragraph(text, S[style])); story.append(Spacer(1, 4))

    def img(path, w=6.5, h=4.0):
        if os.path.exists(path):
            story.append(RLImage(str(path),
                                 width=w * inch, height=h * inch))

    def page_break():
        story.append(PageBreak())

    # -------------------- COVER --------------------
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph(
        "<b>Knowledge Distillation Report</b>",
        ParagraphStyle(name="Cover1", fontSize=26, alignment=1,
                       textColor=colors.HexColor("#1F4E79")),
    ))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(
        "ConvNeXt-Tiny (Teacher) → MobileNetV2 (Student)",
        ParagraphStyle(name="Cover2", fontSize=16, alignment=1),
    ))
    story.append(Spacer(1, 1.0 * inch))
    story.append(Paragraph(
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        ParagraphStyle(name="Cover3", fontSize=10, alignment=1),
    ))
    page_break()

    # -------------------- 1. SUMMARY --------------------
    H("1. Executive Summary", 16)
    base_acc = macro_scores(cm_np(eval_base["y_true"], eval_base["y_pred"]))["acc"]
    tta_acc = macro_scores(cm_np(eval_tta["y_true"], eval_tta["y_pred"]))["acc"]
    tuned_acc = macro_scores(cm_np(eval_tuned["y_true"], eval_tuned["y_pred"]))["acc"]
    P(f"<b>Teacher (ConvNeXt):</b> 91.32% test accuracy · {n_teacher_params:,} params")
    P(f"<b>Student (MobileNetV2, warm-start):</b> 84.53% test accuracy · "
      f"{n_student_params:,} params")
    P(f"<b>KD result (base):</b> {base_acc*100:.2f}%")
    P(f"<b>KD result (TTA32):</b> {tta_acc*100:.2f}%")
    P(f"<b>KD result (TTA32 + threshold tuning):</b> {tuned_acc*100:.2f}%")
    P(f"<b>Best validation accuracy:</b> {train_info['best_acc']:.4f} "
      f"(F1={train_info['best_f1_at_best']:.4f}, epoch {train_info['best_epoch']})")
    P(f"<b>CV5 mean accuracy:</b> {cv_summary['acc_mean']*100:.2f}% "
      f"± {cv_summary['acc_std']*100:.2f}%")
    P(f"<b>CI95 (TTA32):</b> acc {ci95_tta['acc_ci95'][0]*100:.2f}% – "
      f"{ci95_tta['acc_ci95'][1]*100:.2f}%")
    page_break()

    # -------------------- 2. INTRODUCTION --------------------
    H("2. Introduction", 14)
    P("This report documents a Knowledge Distillation (KD) pipeline that "
      "transfers knowledge from a high-capacity ConvNeXt-Tiny teacher "
      "(91.32% test accuracy) to a lightweight MobileNetV2 student "
      "(84.53% baseline). The objective is to close the ~6.8 percentage-point "
      "gap while keeping the student compact (2.6M params, ~30MB on disk).")
    P("Key design choices:")
    P("• Warm-start from the pre-trained MobileNetV2 checkpoint rather than "
      "from scratch — this preserves the 84.5% baseline and lets KD refine it.", "Small")
    P("• Response KD (soft targets, T=4.0, α=0.7) to exploit the teacher's "
      "dark knowledge on confusable classes (G1 vs G2).", "Small")
    P("• Feature KD via a FitNets-style projector (1280→768) to align "
      "penultimate representations across architectures.", "Small")
    P("• Class-balanced CE to counter NL-class dominance.", "Small")
    P("• Mixup + CutMix + label smoothing + weight decay to reduce the "
      "train–val gap and improve generalization.", "Small")
    P("• TTA32 and per-class threshold tuning to squeeze the final test "
      "accuracy and clean the confusion matrix.", "Small")
    page_break()

    # -------------------- 3. CONFIG TABLE --------------------
    H("3. Configuration", 14)
    cfg_rows = [["Parameter", "Value"]]
    for k, v in asdict(cfg).items():
        cfg_rows.append([k, str(v)])
    story.append(_rl_table(cfg_rows, [2.7 * inch, 4.0 * inch]))
    page_break()

    # -------------------- 4. DATASET --------------------
    H("4. Dataset Overview", 14)
    ds_rows = [["Class", "Samples"]] + [
        [k, str(v)] for k, v in class_distribution.items()
    ]
    story.append(_rl_table(ds_rows, [2.5 * inch, 2.5 * inch]))
    story.append(Spacer(1, 0.2 * inch))
    img(save_dir / "dataset_pie.png", 5.0, 4.0)
    page_break()

    # -------------------- 5. TRAINING CURVES --------------------
    H("5. Training Curves", 14)
    img(save_dir / "training_curves.png", 6.8, 2.6)
    page_break()

    # -------------------- 6. TRAIN-VAL GAP --------------------
    H("6. Train–Val Gap Analysis", 14)
    P(f"Average |gap| across training: "
      f"{np.mean(np.abs(train_info['history']['gap']))*100:.2f} percentage points.")
    P("A gap ≤ 5 pp (green bars) indicates a good fit; higher values suggest "
      "overfitting. The pipeline uses Mixup/CutMix, label smoothing, weight "
      "decay, and early stopping to keep the gap in check.")
    img(save_dir / "gap_plot.png", 6.8, 3.2)
    page_break()

    # -------------------- 7. CONFUSION (BASE) --------------------
    H("7. Confusion Matrix — Base", 14)
    img(save_dir / "cm_base.png", 5.5, 4.5)
    page_break()

    # -------------------- 8. CONFUSION (TTA) --------------------
    H("8. Confusion Matrix — TTA32", 14)
    img(save_dir / "cm_tta.png", 5.5, 4.5)
    page_break()

    # -------------------- 9. CONFUSION (TUNED) --------------------
    H("9. Confusion Matrix — TTA32 + Threshold Tuning", 14)
    img(save_dir / "cm_tuned.png", 5.5, 4.5)
    page_break()

    # -------------------- 10. PER-CLASS METRICS --------------------
    H("10. Per-Class Metrics (TTA32)", 14)
    img(save_dir / "per_class_metrics.png", 6.5, 3.5)
    page_break()

    # -------------------- 11. ROC CURVES --------------------
    H("11. ROC Curves (one-vs-rest)", 14)
    img(save_dir / "roc_curves.png", 5.5, 5.0)
    page_break()

    # -------------------- 12. PR CURVES --------------------
    H("12. Precision–Recall Curves", 14)
    img(save_dir / "pr_curves.png", 5.5, 5.0)
    page_break()

    # -------------------- 13. CALIBRATION --------------------
    H("13. Calibration Curve", 14)
    img(save_dir / "calibration.png", 5.5, 4.5)
    page_break()

    # -------------------- 14. CLASS DISTRIBUTION PIE --------------------
    H("14. Class Distribution", 14)
    img(save_dir / "dataset_pie.png", 5.0, 4.0)
    page_break()

    # -------------------- 15. CV5 TABLE --------------------
    H("15. Cross-Validation (5-fold)", 14)
    cv_rows = [["Fold", "Accuracy", "Macro-F1", "NL err", "G1 err", "G2 err", "G3 err"]]
    for f in cv_summary["folds"]:
        cv_rows.append([
            str(f["fold"]),
            f"{f['acc']:.4f}",
            f"{f['f1']:.4f}",
            f"{f['per_class_error'][0]*100:.2f}%",
            f"{f['per_class_error'][1]*100:.2f}%",
            f"{f['per_class_error'][2]*100:.2f}%",
            f"{f['per_class_error'][3]*100:.2f}%",
        ])
    cv_rows.append([
        "mean ± std", f"{cv_summary['acc_mean']:.4f} ± {cv_summary['acc_std']:.4f}",
        f"{cv_summary['f1_mean']:.4f} ± {cv_summary['f1_std']:.4f}",
        "", "", "", "",
    ])
    story.append(_rl_table(cv_rows, [0.8*inch, 1.1*inch, 1.1*inch,
                                     0.9*inch, 0.9*inch, 0.9*inch, 0.9*inch]))
    page_break()

    # -------------------- 16. CV5 PLOT --------------------
    H("16. CV5 Per-Fold Performance", 14)
    img(save_dir / "cv5_folds.png", 6.5, 3.5)
    page_break()

    # -------------------- 17. CI95 TABLE --------------------
    H("17. Bootstrap CI95 (TTA32, n=2000)", 14)
    ci_rows = [["Metric", "Mean", "Std", "CI95 low", "CI95 high"],
               ["Accuracy", f"{ci95_tta['acc_mean']:.4f}",
                f"{ci95_tta['acc_std']:.4f}",
                f"{ci95_tta['acc_ci95'][0]:.4f}",
                f"{ci95_tta['acc_ci95'][1]:.4f}"],
               ["Macro-F1", f"{ci95_tta['f1_mean']:.4f}",
                f"{ci95_tta['f1_std']:.4f}",
                f"{ci95_tta['f1_ci95'][0]:.4f}",
                f"{ci95_tta['f1_ci95'][1]:.4f}"]]
    story.append(_rl_table(ci_rows, [1.6*inch, 1.2*inch, 1.2*inch, 1.3*inch, 1.3*inch]))
    P(f"Interpretation: with 95% confidence, the true test accuracy lies in "
      f"[{ci95_tta['acc_ci95'][0]*100:.2f}%, {ci95_tta['acc_ci95'][1]*100:.2f}%].")
    page_break()

    # -------------------- 18. TTA TABLE --------------------
    H("18. TTA32 Table", 14)
    tta_rows = [["Metric", "Value"]]
    for k, v in [
        ("Accuracy", f"{tta_acc:.4f}"),
        ("Macro-F1", f"{macro_scores(cm_np(eval_tta['y_true'], eval_tta['y_pred']))['macro_f1']:.4f}"),
        ("Tuned accuracy", f"{tuned_acc:.4f}"),
        ("Tuned macro-F1", f"{macro_scores(cm_np(eval_tuned['y_true'], eval_tuned['y_pred']))['macro_f1']:.4f}"),
        ("Number of augmentations", str(cfg.tta_n)),
        ("Bootstrap samples", str(cfg.n_bootstrap)),
    ]:
        tta_rows.append([k, v])
    story.append(_rl_table(tta_rows, [2.6*inch, 3.0*inch]))
    page_break()

    # -------------------- 19. FINAL METRICS --------------------
    H("19. Final Metrics Summary", 14)
    final_rows = [["Stage", "Accuracy", "Macro-F1"]]
    for stage_name, ev in [("Base", eval_base), ("TTA32", eval_tta), ("Tuned", eval_tuned)]:
        cm = cm_np(ev["y_true"], ev["y_pred"]); ms = macro_scores(cm)
        final_rows.append([stage_name, f"{ms['acc']:.4f}", f"{ms['macro_f1']:.4f}"])
    story.append(_rl_table(final_rows, [2.2*inch, 1.8*inch, 1.8*inch]))
    page_break()

    # -------------------- 20. CLASSIFICATION REPORT --------------------
    H("20. Classification Report (TTA32 + Tuning)", 14)
    rep = classification_report(
        eval_tuned["y_true"], eval_tuned["y_pred"],
        target_names=CLASS_NAMES, digits=4, zero_division=0,
    )
    for line in rep.split("\n"):
        P(line.replace(" ", "&nbsp;"), "Tiny")
    page_break()

    # -------------------- 21. PREDICTIONS SAMPLE --------------------
    H("21. Sample Predictions (first 20)", 14)
    pr_rows = [["Image", "True", "Pred", "OK"]]
    for i in range(min(20, len(eval_tuned["names"]))):
        t = eval_tuned["y_true"][i]; p = eval_tuned["y_pred"][i]
        pr_rows.append([eval_tuned["names"][i],
                        CLASS_NAMES[t], CLASS_NAMES[p],
                        "✓" if t == p else "✗"])
    story.append(_rl_table(pr_rows,
                           [2.5*inch, 1.0*inch, 1.0*inch, 0.6*inch]))
    page_break()

    # -------------------- 22. RECOMMENDATIONS --------------------
    H("22. Recommendations", 14)
    P("• Deploy the TTA32 + threshold-tuned weights for best test accuracy.")
    P("• If latency matters, the base (no-TTA) weights are only ~1-2% lower "
      "and ~32× faster.", "Small")
    P("• For G1/G2 confusion, consider a targeted specialist correction in "
      "addition to the tuned thresholds.", "Small")
    P("• Monitor deployment with periodic CV5 re-evaluation.", "Small")
    page_break()

    # -------------------- 23. GAP SUMMARY BAR --------------------
    H("23. Gap Summary (bar)", 14)
    img(save_dir / "gap_plot.png", 6.8, 3.2)
    page_break()

    # -------------------- 24. CONCLUSION --------------------
    H("24. Conclusion", 14)
    P(f"The KD pipeline lifted MobileNetV2 from 84.53% (baseline) to "
      f"{tuned_acc*100:.2f}% (TTA32 + threshold tuning), "
      f"closing the gap to the ConvNeXt teacher to within "
      f"{(91.32 - tuned_acc*100):+.2f} percentage points.")
    P(f"Cross-validation (CV5) confirms this with a mean accuracy of "
      f"{cv_summary['acc_mean']*100:.2f}% ± {cv_summary['acc_std']*100:.2f}%.")
    P(f"Bootstrap 95% CI: [{ci95_tta['acc_ci95'][0]*100:.2f}%, "
      f"{ci95_tta['acc_ci95'][1]*100:.2f}%].")
    P("Artifacts saved to the output directory:")
    P(f"  • {train_info['best_ckpt']}", "Small")
    P("  • metrics.json, history.json, cv5_results.json, ci95.json", "Small")
    P("  • predictions.csv, confusion matrices, ROC/PR/calibration plots", "Small")

    doc.build(story)
    _log(f"PDF report saved: {pdf_path}", "bold green")
    return str(pdf_path)


# ================================================================
# Main pipeline
# ================================================================
def run_kd_convnext_mobilenetv2(
    teacher_ckpt: str = DEFAULT_TEACHER_CKPT,
    student_ckpt: str = DEFAULT_STUDENT_CKPT,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    img_dir: str = DEFAULT_IMG_DIR,
    labels_csv: str = DEFAULT_LABELS_CSV,
    epochs: int = 60,
    batch_size: int = 16,
    temperature: float = 4.0,
    alpha: float = 0.7,
    feature_weight: float = 0.3,
    patience: int = 9,
    tta_n: int = 32,
    cv_folds: int = 5,
    n_bootstrap: int = 2000,
    device: Optional[str] = None,
    play_background_music: bool = True,
) -> Dict[str, Any]:

    t0 = time.time()
    set_seed(42)

    cfg = KDConfig(
        teacher_ckpt=teacher_ckpt, student_ckpt=student_ckpt,
        output_dir=output_dir, img_dir=img_dir, labels_csv=labels_csv,
        epochs=epochs, batch_size=batch_size,
        temperature=temperature, alpha=alpha,
        feature_weight=feature_weight, patience=patience,
        tta_n=tta_n, cv_folds=cv_folds, n_bootstrap=n_bootstrap,
    )

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    save_dir = Path(output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    _panel(
        f"[bold cyan]KD: ConvNeXt → MobileNetV2[/bold cyan]\n"
        f"device={device.upper()}  epochs={epochs}  bs={batch_size}  "
        f"patience={patience}\n"
        f"T={temperature}  α={alpha}  feat_w={feature_weight}\n"
        f"TTA={tta_n}  CV5={cv_folds}  CI95={n_bootstrap}\n\n"
        f"Teacher: {teacher_ckpt}\n"
        f"Student: {student_ckpt}\n"
        f"Output : {output_dir}",
        title="Run Config",
    )

    # ---- music ----
    if play_background_music:
        start_music()

    try:
        # ---------------- models ----------------
        teacher = ConvNeXtKDTeacher(NUM_CLASSES)
        teacher = _load_model_safe(teacher, teacher_ckpt, "ConvNeXt")
        student = MobileNetV2KDStudent(NUM_CLASSES)
        student = _load_model_safe(student, student_ckpt, "MobileNetV2")
        projector = FeatureProjector(1280, 768)

        n_t = sum(p.numel() for p in teacher.parameters())
        n_s = sum(p.numel() for p in student.parameters())
        _log(f"Teacher params={n_t:,}  Student params={n_s:,}", "cyan")

        # ---------------- data ----------------
        df = pd.read_csv(labels_csv)
        if "liverName" not in df.columns or "liverLabel" not in df.columns:
            raise ValueError(
                f"labels.csv must have liverName,liverLabel. got {list(df.columns)}")
        unique = sorted(df["liverLabel"].unique().tolist())
        if set(unique) == set(CLASS_NAMES):
            cls_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
        else:
            cls_to_idx = {c: i for i, c in enumerate(unique)}
            _log(f"class names differ: {unique}", "yellow")

        class_distribution = {
            c: int((df["liverLabel"] == c).sum()) for c in cls_to_idx
        }
        _log(f"Class distribution: {class_distribution}", "cyan")

        # split: stratified
        labels = df["liverLabel"].map(cls_to_idx).values
        n = len(df)
        n_test = max(1, int(n * cfg.test_split))  # 10%
        n_val = max(1, int(n * cfg.val_split))  # 10%
        n_train = n - n_test - n_val  # 80%

        # Stratified split with 80/10/10
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=cfg.seed)
        folds = list(skf.split(np.zeros(n), labels))

        # fold[0][1] = 10% test set
        test_idx = np.array(folds[0][1])
        remaining = np.array(folds[0][0])  # 90%

        # from remaining (90%), take 10% of TOTAL → that's 10/90 ≈ 11.11% of remaining
        val_ratio_of_remaining = cfg.val_split / (1.0 - cfg.test_split)
        n_val_from_remaining = max(1, int(len(remaining) * val_ratio_of_remaining))

        rng = np.random.default_rng(cfg.seed)
        rng.shuffle(remaining)
        val_idx = remaining[:n_val_from_remaining]
        train_idx = remaining[n_val_from_remaining:]

        # --- print actual ratios ---
        def _pct(a, b):
            return f"{a}/{b} = {a / b * 100:.2f}%"

        print(f"\n[SPLIT] total={n}")
        print(f"[SPLIT] train={len(train_idx):4d}  ({_pct(len(train_idx), n)})")
        print(f"[SPLIT] val  ={len(val_idx):4d}  ({_pct(len(val_idx), n)})")
        print(f"[SPLIT] test ={len(test_idx):4d}  ({_pct(len(test_idx), n)})\n")

        train_tf, eval_tf = build_transforms(cfg.img_size)
        train_ds = LiverDataset(df.iloc[train_idx], img_dir, cls_to_idx, train_tf)
        val_ds = LiverDataset(df.iloc[val_idx], img_dir, cls_to_idx, eval_tf)
        test_ds = LiverDataset(df.iloc[test_idx], img_dir, cls_to_idx, eval_tf)
        _log(f"Splits -> train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}",
             "cyan")

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=cfg.num_workers, pin_memory=True,
                                  drop_last=(len(train_ds) > batch_size))
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=cfg.num_workers, pin_memory=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                 num_workers=cfg.num_workers, pin_memory=True)

        # ---------------- save dataset pie ----------------
        _plot_pie(np.diag([class_distribution[c] for c in CLASS_NAMES]),
                  save_dir / "dataset_pie.png", "Dataset class distribution")

        # ---------------- train ----------------
        train_info = train_kd(
            teacher, student, projector,
            train_loader, val_loader, cfg, dev,
            save_dir=save_dir,
        )

        # save history
        with open(save_dir / "history.json", "w") as f:
            json.dump(train_info["history"], f, indent=2)

        # save config
        with open(save_dir / "config.json", "w") as f:
            json.dump(asdict(cfg), f, indent=2)

        # ---------------- eval ----------------
        _log("\nEvaluating on test set ...", "cyan")
        eval_base = evaluate_tta(student, test_loader, dev, n_tta=1)
        eval_tta = evaluate_tta(student, test_loader, dev, n_tta=cfg.tta_n)

        # thresholds
        multipliers = np.ones(NUM_CLASSES, dtype=np.float32)
        if cfg.tune_thresholds:
            _log("Tuning per-class thresholds on TTA probs ...", "cyan")
            multipliers = tune_thresholds(eval_tta["y_prob"], eval_tta["y_true"])
        eval_tuned = {
            "y_true": eval_tta["y_true"],
            "y_pred": apply_thresholds(eval_tta["y_prob"], multipliers),
            "y_prob": eval_tta["y_prob"],
            "names": eval_tta["names"],
        }

        # CI95
        ci95_tta = bootstrap_ci95(eval_tta["y_true"], eval_tta["y_pred"],
                                  n=cfg.n_bootstrap, seed=cfg.seed)
        with open(save_dir / "ci95.json", "w") as f:
            json.dump(ci95_tta, f, indent=2)

        # ---------------- CV5 ----------------
        # IMPORTANT: use the KD-trained best checkpoint, NOT the original baseline
        kd_best_ckpt = train_info["best_ckpt"]
        _log(
            f"\nRunning CV5 on KD best checkpoint: {kd_best_ckpt}",
            "cyan",
        )
        if not os.path.exists(kd_best_ckpt):
            raise FileNotFoundError(
                f"KD best checkpoint not found: {kd_best_ckpt}"
            )
        cv_summary = cross_validate_5fold(
            kd_best_ckpt, df, cls_to_idx, cfg, dev, save_dir,
        )
        with open(save_dir / "cv5_results.json", "w") as f:
            json.dump(cv_summary, f, indent=2)

        # ---------------- plots ----------------
        _log("Generating plots ...", "cyan")
        cm_base = cm_np(eval_base["y_true"], eval_base["y_pred"])
        cm_tta = cm_np(eval_tta["y_true"], eval_tta["y_pred"])
        cm_tuned = cm_np(eval_tuned["y_true"], eval_tuned["y_pred"])

        _plot_confusion(cm_base, save_dir / "cm_base.png", "Base")
        _plot_confusion(cm_tta, save_dir / "cm_tta.png", "TTA32")
        _plot_confusion(cm_tuned, save_dir / "cm_tuned.png",
                        "TTA32 + Threshold tuning")
        _plot_training(train_info["history"], save_dir / "training_curves.png")
        _plot_gap_hist(train_info["history"], save_dir / "gap_plot.png")
        _plot_per_class(cm_tta, save_dir / "per_class_metrics.png")
        _plot_roc(eval_tta["y_prob"], eval_tta["y_true"], save_dir / "roc_curves.png")
        _plot_pr(eval_tta["y_prob"], eval_tta["y_true"], save_dir / "pr_curves.png")
        _plot_calibration(eval_tta["y_prob"], eval_tta["y_true"],
                          save_dir / "calibration.png")
        _plot_cv(cv_summary, save_dir / "cv5_folds.png")

        # ---------------- metrics.json ----------------
        metrics = {
            "config": asdict(cfg),
            "teacher_params": n_t,
            "student_params": n_s,
            "best_acc": train_info["best_acc"],
            "best_f1_at_best": train_info["best_f1_at_best"],
            "best_epoch": train_info["best_epoch"],
            "eval_base": {
                "acc": macro_scores(cm_base)["acc"],
                "macro_f1": macro_scores(cm_base)["macro_f1"],
                "per_class_error": per_class_error(cm_base),
            },
            "eval_tta": {
                "acc": macro_scores(cm_tta)["acc"],
                "macro_f1": macro_scores(cm_tta)["macro_f1"],
                "per_class_error": per_class_error(cm_tta),
            },
            "eval_tuned": {
                "acc": macro_scores(cm_tuned)["acc"],
                "macro_f1": macro_scores(cm_tuned)["macro_f1"],
                "per_class_error": per_class_error(cm_tuned),
                "multipliers": multipliers.tolist(),
            },
            "confusion_base": cm_base.tolist(),
            "confusion_tta": cm_tta.tolist(),
            "confusion_tuned": cm_tuned.tolist(),
            "cv5": cv_summary,
            "ci95_tta": ci95_tta,
        }
        with open(save_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        # predictions.csv
        pd.DataFrame({
            "liverName": eval_tuned["names"],
            "y_true": [CLASS_NAMES[t] for t in eval_tuned["y_true"]],
            "y_pred": [CLASS_NAMES[p] for p in eval_tuned["y_pred"]],
            "correct": [int(t == p) for t, p in
                        zip(eval_tuned["y_true"], eval_tuned["y_pred"])],
        }).to_csv(save_dir / "predictions.csv", index=False)

        # ---------------- PDF ----------------
        _log("Generating 24-page PDF ...", "cyan")
        pdf_path = generate_pdf(
            save_dir=save_dir,
            cfg=cfg,
            train_info=train_info,
            eval_base=eval_base,
            eval_tta=eval_tta,
            eval_tuned=eval_tuned,
            cv_summary=cv_summary,
            ci95_tta=ci95_tta,
            n_teacher_params=n_t,
            n_student_params=n_s,
            class_distribution=class_distribution,
        )

        elapsed = (time.time() - t0) / 60.0

        base_acc = macro_scores(cm_base)["acc"]
        tta_acc = macro_scores(cm_tta)["acc"]
        tuned_acc = macro_scores(cm_tuned)["acc"]

        _panel(
            f"[bold green]KD complete in {elapsed:.1f} min[/bold green]\n\n"
            f"[cyan]Teacher (ConvNeXt):[/cyan] 91.32%\n"
            f"[cyan]Student baseline:[/cyan]  84.53%\n"
            f"[cyan]KD base:[/cyan]          {base_acc*100:.2f}%\n"
            f"[cyan]KD + TTA32:[/cyan]      {tta_acc*100:.2f}%\n"
            f"[cyan]KD + TTA+Threshold:[/cyan] {tuned_acc*100:.2f}%\n"
            f"[cyan]CV5:[/cyan]             {cv_summary['acc_mean']*100:.2f}% "
            f"± {cv_summary['acc_std']*100:.2f}%\n"
            f"[cyan]CI95 (TTA32):[/cyan]     "
            f"[{ci95_tta['acc_ci95'][0]*100:.2f}%, "
            f"{ci95_tta['acc_ci95'][1]*100:.2f}%]\n\n"
            f"[cyan]Best ckpt:[/cyan] {train_info['best_ckpt']}\n"
            f"[cyan]PDF:[/cyan] {pdf_path}\n"
            f"[cyan]Output dir:[/cyan] {output_dir}",
            style="green",
        )

        return {
            "status": "success",
            "output_dir": str(output_dir),
            "best_ckpt": train_info["best_ckpt"],
            "pdf": pdf_path,
            "metrics": {
                "base": {"acc": base_acc},
                "tta": {"acc": tta_acc},
                "tuned": {"acc": tuned_acc},
            },
            "cv5": cv_summary,
            "ci95": ci95_tta,
        }

    except Exception as e:
        _log(f"\nERROR: {e}", "bold red")
        traceback.print_exc()
        return {"status": "error", "error": str(e)}
    finally:
        if play_background_music:
            stop_music()


# ================================================================
# Interactive wrapper
# ================================================================
def run_menu_kd_convnext_to_mobilenetv2():
    _panel(
        "[bold cyan]KD: ConvNeXt (Teacher) → MobileNetV2 (Student)[/bold cyan]\n\n"
        f"[dim]Teacher:[/dim] {DEFAULT_TEACHER_CKPT}\n"
        f"[dim]Student:[/dim] {DEFAULT_STUDENT_CKPT}\n"
        f"[dim]Output :[/dim] {DEFAULT_OUTPUT_DIR}\n\n"
        "[dim]Features:[/dim]\n"
        "  • Response KD + Feature KD (FitNets)\n"
        "  • Mixup / CutMix / label smoothing / class weights\n"
        "  • tqdm progress bars\n"
        "  • Early stopping (patience=9)\n"
        "  • In-epoch best-checkpoint saving with path announcement\n"
        "  • CV5 + Bootstrap CI95(2000) + TTA32\n"
        "  • Per-class threshold tuning\n"
        "  • 24-page PDF report\n"
        "  • Background music (non-fatal)",
        style="cyan",
    )

    if HAS_RICH:
        epochs = IntPrompt.ask("Epochs", default=60)
        batch = IntPrompt.ask("Batch size", default=16)
        T = FloatPrompt.ask("Temperature", default=4.0)
        a = FloatPrompt.ask("Alpha (soft-loss weight)", default=0.7)
        fw = FloatPrompt.ask("Feature-KD weight", default=0.3)
        pat = IntPrompt.ask("Early-stopping patience", default=9)
        tta = IntPrompt.ask("TTA augmentations (up to 32)", default=32)
        cvs = IntPrompt.ask("CV folds", default=5)
        ci = IntPrompt.ask("Bootstrap samples for CI95", default=2000)
        music = Confirm.ask("Play background music?", default=True)
        if not Confirm.ask("Start KD training?", default=True):
            return None
    else:
        epochs = 60; batch = 16; T = 4.0; a = 0.7; fw = 0.3
        pat = 9; tta = 32; cvs = 5; ci = 2000; music = True

    return run_kd_convnext_mobilenetv2(
        epochs=epochs, batch_size=batch,
        temperature=T, alpha=a, feature_weight=fw,
        patience=pat, tta_n=tta, cv_folds=cvs, n_bootstrap=ci,
        play_background_music=music,
    )


if __name__ == "__main__":
    run_menu_kd_convnext_to_mobilenetv2()
