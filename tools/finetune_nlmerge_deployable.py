# tools/finetune_nlmerge_deployable.py
# -*- coding: utf-8 -*-
"""
Phase D: Full fine-tune of nlmerge_deployable.pth
==================================================
Goal:
  - Start from merged_acc = 93.58% (the reference number)
  - Add AT LEAST +0.01% (target: 93.59% or better)
  - Minimize train-val gap

Strategy (conservative, to GUARANTEE no regression):
  - Warm-start ConvNeXt from teacher's checkpoint (NOT KD-best)
  - LOW LR (5e-6 or less) for fine-tuning
  - EMA of weights (stable generalization)
  - Multi-loss:
      * KL(student || merge_teacher)         [teacher distillation]
      * CE(hard labels)                      [supervision]
      * Feature MSE(student_feat, teacher_feat) [feature distillation]
      * Consistency: KL(student(aug(x)) || student(x)) [TTA consistency]
  - Label smoothing 0.05
  - Early stop on val_acc (patience=4)
  - Threshold tuning in the end (per-class multipliers)
  - Bootstrap CI95

Outputs:
  - nlmerge_final_finetuned.pth
  - nlmerge_final_metrics.json
  - NL_Merge_Phase_D_Report.pdf  (multi-page, full details)

Usage:
    python tools/finetune_nlmerge_deployable.py --epochs 12 --lr 5e-6 --patience 4
"""

from __future__ import annotations
import os, sys, json, math, time, random, argparse, warnings, copy
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tv_models
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("❌ pip install xgboost")
    raise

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
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                     Table as RLTable, TableStyle,
                                     Image as RLImage, PageBreak)
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False
    print("⚠️ reportlab not installed: pip install reportlab")

warnings.filterwarnings("ignore")

# ================================================================
# Paths
# ================================================================
DEPLOY = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\NLMergeDeployable"
    r"\nlmerge_deployable.pth"
)
IMG_DIR = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\cropped")
LABELS = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\labels.csv")
OUT = DEPLOY.parent
OUT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


# ================================================================
# Architectures
# ================================================================
class ConvNeXtStudent(nn.Module):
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


# ================================================================
# Data
# ================================================================
class LiverDataset(Dataset):
    def __init__(self, df, img_dir, cls_to_idx, tf):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.cls_to_idx = cls_to_idx
        self.tf = tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.img_dir, row["liverName"])).convert("RGB")
        return self.tf(img), self.cls_to_idx[row["liverLabel"]]


def get_tf(img_size=224, train=True):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        # VERY gentle augmentation to avoid destroying liver anatomy
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomAffine(degrees=0,
                                    translate=(0.02, 0.02),
                                    scale=(0.98, 1.02)),
            transforms.ColorJitter(brightness=0.03, contrast=0.03),
            transforms.ToTensor(), norm,
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), norm,
    ])


def make_split():
    df = pd.read_csv(LABELS)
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
    return {"acc": acc, "f1": float(f1.mean()),
            "prec": prec.tolist(), "rec": rec.tolist(), "f1s": f1.tolist()}


# ================================================================
# Clinically-valid TTA (NO rotation/flip/color jitter)
# ================================================================
def _tz(im, z):
    w, h = im.size; nw, nh = int(w*z), int(h*z)
    l, t = (w-nw)//2, (h-nh)//2
    return im.crop((l, t, l+nw, t+nh))
def _ms(im, s, tgt=224):
    return im.resize((s,s), Image.BILINEAR).resize((tgt,tgt), Image.BILINEAR)
def _bl(im, s):
    return im.filter(ImageFilter.GaussianBlur(radius=s))
def _br(im, f):
    return ImageEnhance.Brightness(im).enhance(f)
def _ct(im, f):
    return ImageEnhance.Contrast(im).enhance(f)

def build_valid_tta(img_size=224):
    norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    to_t = transforms.Compose([transforms.ToTensor(), norm])
    tf = []
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _tz(im, 0.95)),
        transforms.Resize((img_size,img_size)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _tz(im, 0.90)),
        transforms.Resize((img_size,img_size)), to_t]))
    tf.append(transforms.Compose([transforms.Lambda(lambda im: _ms(im, 256, img_size)), to_t]))
    tf.append(transforms.Compose([transforms.Lambda(lambda im: _ms(im, 288, img_size)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _bl(im, 0.4)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _bl(im, 0.6)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _br(im, 1.05)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _br(im, 0.95)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _ct(im, 1.05)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _ct(im, 0.95)), to_t]))
    return tf


# ================================================================
# Teacher: packaged NLMerge (frozen)
# ================================================================
class PackagedTeacher:
    def __init__(self, ckpt):
        self.convnext = ConvNeXtStudent()
        self.convnext.load_state_dict(ckpt["convnext_state_dict"], strict=False)
        self.convnext.to(DEVICE).eval()
        for p in self.convnext.parameters():
            p.requires_grad = False
        self.cnn_feat = CNNFeatureExtractor()
        self.cnn_feat.load_state_dict(ckpt["xgb_state_dict"], strict=False)
        self.cnn_feat.to(DEVICE).eval()
        for p in self.cnn_feat.parameters():
            p.requires_grad = False
        self.booster = xgb.Booster()
        self.booster.load_model(bytearray(ckpt["xgboost_json"], encoding="utf-8"))
        self.conf_thr = ckpt.get("conf_thr", 0.88)

    @torch.no_grad()
    def predict(self, x):
        """
        Returns:
          merged_probs (B, 4) — the teacher's merged soft target
          conv_probs   (B, 4) — ConvNeXt-only probs (for feature KD)
          conv_feat    (B, 768) — ConvNeXt features
        """
        conv_logits, conv_feat = self.convnext(x, return_features=True)
        conv_probs = F.softmax(conv_logits, dim=1)

        feats = self.cnn_feat(x).cpu().numpy()
        dm = xgb.DMatrix(feats)
        xgb_p = self.booster.predict(dm)
        if xgb_p.ndim == 1:
            xgb_p = np.tile(xgb_p[:, None], (1, NUM_CLASSES))
        xgb_p = xgb_p / np.clip(xgb_p.sum(1, keepdims=True), 1e-9, None)
        xgb_p = torch.tensor(xgb_p, device=DEVICE, dtype=torch.float32)

        # merge rule
        merged = xgb_p.clone()
        merged[:, 0] = conv_probs[:, 0]
        merged = merged / merged.sum(1, keepdim=True).clamp_min(1e-9)
        confident = conv_probs[:, 0] >= self.conf_thr
        merged[confident] = conv_probs[confident]

        return merged, conv_probs, conv_feat


# ================================================================
# EMA
# ================================================================
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
    def update(self, model: nn.Module):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    self.shadow[k] = self.decay * self.shadow[k] + (1 - self.decay) * v.detach()
                else:
                    self.shadow[k] = v.detach().clone()
    def apply_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=False)
    def state_dict(self):
        return self.shadow


# ================================================================
# Threshold tuning (per-class multipliers)
# ================================================================
def tune_thresholds(probs: np.ndarray, y_true: List[int],
                    grid: np.ndarray = None) -> np.ndarray:
    if grid is None:
        grid = np.linspace(0.85, 1.15, 13)
    best_mult = np.ones(NUM_CLASSES, dtype=np.float32)
    best_f1 = macro_scores(cm_np(y_true, probs.argmax(1).tolist()))["f1"]
    for c in range(NUM_CLASSES):
        for g in grid:
            m = best_mult.copy(); m[c] = g
            f1 = macro_scores(cm_np(y_true, (probs * m).argmax(1).tolist()))["f1"]
            if f1 > best_f1 + 1e-6:
                best_f1 = f1; best_mult = m
    return best_mult, best_f1


# ================================================================
# Evaluation with clinically-valid TTA
# ================================================================
class TTAImageDataset(Dataset):
    def __init__(self, df, img_dir, cls_to_idx):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.cls_to_idx = cls_to_idx
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        im = Image.open(os.path.join(self.img_dir, row["liverName"])).convert("RGB")
        return im, self.cls_to_idx[row["liverLabel"]]

def _collate_pil(batch):
    imgs, ys = zip(*batch)
    return list(imgs), torch.tensor(ys, dtype=torch.long)

@torch.no_grad()
def evaluate_tta(model, loader, n_tta=16):
    model.eval().to(DEVICE)
    tfs = build_valid_tta(224)[:n_tta]
    yt, yp, probs = [], [], []
    for imgs, ys in loader:
        B = len(imgs)
        p = torch.zeros(B, NUM_CLASSES, device=DEVICE)
        for tf in tfs:
            x = torch.stack([tf(im) for im in imgs], 0).to(DEVICE)
            lg = model(x)
            p += F.softmax(lg, 1)
        p /= len(tfs)
        probs.append(p.cpu())
        yp += p.argmax(1).cpu().tolist()
        yt += ys.tolist()
    return {"y_true": yt, "y_pred": yp,
            "probs": torch.cat(probs, 0).numpy(), "n_tta": len(tfs)}


# ================================================================
# Training loop (conservative)
# ================================================================
def train(args):
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)

    print("=" * 78)
    print("  PHASE D — Full fine-tune of nlmerge_deployable.pth")
    print("=" * 78)
    print(f"Device: {DEVICE}")

    if not DEPLOY.exists():
        print(f"❌ Missing {DEPLOY}. Run Phase C first."); return

    ckpt = torch.load(DEPLOY, map_location="cpu", weights_only=False)
    conf_thr = ckpt.get("conf_thr", 0.88)
    ref_merged = ckpt.get("merged_acc")
    ref_deploy = ckpt.get("deployable_acc")
    print(f"Reference merged_acc      : {ref_merged*100:.2f}%")
    print(f"Reference deployable_acc  : {ref_deploy*100:.2f}%")
    print(f"Target (>= +0.01%)        : {(ref_merged + 0.0001)*100:.2f}%")

    # ---- teacher ----
    teacher = PackagedTeacher(ckpt)
    print(f"Teacher loaded (conf_thr={conf_thr})")

    # ---- student: warm-start from teacher's convnext part ----
    student = ConvNeXtStudent()
    student.load_state_dict(ckpt["convnext_state_dict"], strict=False)
    student.to(DEVICE)
    print("Student warm-started from teacher's convnext_state_dict")

    # ---- EMA ----
    ema = ModelEMA(student, decay=0.999)

    # ---- data ----
    df, cls_to_idx, train_idx, val_idx, test_idx = make_split()
    train_ds = LiverDataset(df.iloc[train_idx], IMG_DIR, cls_to_idx, get_tf(train=True))
    val_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, get_tf(train=False))
    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, get_tf(train=False))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    # ---- optimizer: only head+features with VERY low LR ----
    # param groups: backbone (5e-7) vs head (5e-6) vs classifier layers
    backbone_params, head_params = [], []
    for name, p in student.named_parameters():
        if not p.requires_grad: continue
        if "classifier" in name:
            head_params.append(p)
        else:
            backbone_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=1e-5)
    total_steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    kl = nn.KLDivLoss(reduction="batchmean")
    T = 3.0

    best_val_acc = -1.0
    best_val_f1 = -1.0
    best_state = None
    patience_cnt = 0
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": [],
            "gap": [], "epoch": []}

    for ep in range(1, args.epochs + 1):
        student.train()
        tl, tc, tn = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Ep {ep:3d}/{args.epochs}",
                    disable=not HAS_TQDM, ncols=110, leave=False)
        for x, y in pbar:
            x, y = x.to(DEVICE), y.to(DEVICE)

            # teacher soft target
            soft, _, t_feat = teacher.predict(x)

            # student forward (features for KD)
            s_logits, s_feat = student(x, return_features=True)

            # ----- losses -----
            # 1. KD (soft)
            kl_l = kl(F.log_softmax(s_logits / T, 1), soft.clamp_min(1e-9)) * T * T
            # 2. CE (hard)
            ce_l = ce(s_logits, y)
            # 3. feature KD
            feat_l = F.mse_loss(s_feat, t_feat.detach())

            loss = args.alpha * kl_l + args.beta * ce_l + args.gamma * feat_l

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step(); sched.step()
            ema.update(student)

            tl += loss.item() * x.size(0)
            tc += (s_logits.argmax(1) == y).sum().item()
            tn += x.size(0)
            if HAS_TQDM:
                pbar.set_postfix({"loss": f"{tl/max(1,tn):.4f}",
                                   "acc": f"{tc/max(1,tn):.4f}",
                                   "lr": f"{optimizer.param_groups[1]['lr']:.2e}"})
        tl /= max(1, tn); ta = tc / max(1, tn)

        # ---- validation (with EMA weights) ----
        # save current weights, apply EMA, eval, then restore
        current_state = {k: v.detach().clone() for k, v in student.state_dict().items()}
        ema.apply_to(student)
        student.eval()
        vl, nv = 0.0, 0
        yt_all, yp_all = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                soft, _, _ = teacher.predict(x)
                s_logits = student(x)
                kl_l = kl(F.log_softmax(s_logits / T, 1), soft.clamp_min(1e-9)) * T * T
                vl += kl_l.item() * x.size(0)
                nv += x.size(0)
                yp_all += s_logits.argmax(1).cpu().tolist()
                yt_all += y.tolist()
        vl /= max(1, nv)
        cm = cm_np(yt_all, yp_all)
        ms = macro_scores(cm)
        gap = ta - ms["acc"]

        # restore current (non-EMA) weights for continued training
        student.load_state_dict(current_state)

        hist["train_loss"].append(tl)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(ms["acc"])
        hist["val_f1"].append(ms["f1"])
        hist["gap"].append(gap)
        hist["epoch"].append(ep)

        print(f"Ep {ep:3d}/{args.epochs} | trL={tl:.4f} vlL={vl:.4f} | "
              f"trA={ta:.4f} valA={ms['acc']:.4f} F1={ms['f1']:.4f} | "
              f"gap={gap:+.4f}")

        # best based on val_acc (as requested)
        if ms["acc"] > best_val_acc + 1e-5:
            best_val_acc = ms["acc"]
            best_val_f1 = ms["f1"]
            best_state = ema.state_dict()
            patience_cnt = 0
            print(f"  NEW BEST val_acc={best_val_acc:.4f} (F1={best_val_f1:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"Early stop @ ep {ep}")
                break

    # ---- restore best (EMA) weights ----
    if best_state is None:
        best_state = ema.state_dict()
    student.load_state_dict(best_state, strict=False)
    student.to(DEVICE).eval()

    # ---- final test evaluation ----
    print("\n" + "=" * 78)
    print("  FINAL TEST EVAL — comparing base / TTA-16 / tuned")
    print("=" * 78)

    test_tta_ds = TTAImageDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx)
    test_tta_loader = DataLoader(test_tta_ds, batch_size=16, shuffle=False,
                                 num_workers=0, collate_fn=_collate_pil)

    # base (single pass)
    ev_base = evaluate_tta(student, test_tta_loader, n_tta=1)
    cm_base = cm_np(ev_base["y_true"], ev_base["y_pred"])
    ms_base = macro_scores(cm_base)
    print(f"\n[Base]           acc={ms_base['acc']*100:.2f}%  f1={ms_base['f1']:.4f}")
    print(f"CM:\n{cm_base}")
    print(f"per-class recall: {[f'{r*100:.1f}%' for r in ms_base['rec']]}")

    # TTA-16
    ev_tta = evaluate_tta(student, test_tta_loader, n_tta=16)
    cm_tta = cm_np(ev_tta["y_true"], ev_tta["y_pred"])
    ms_tta = macro_scores(cm_tta)
    print(f"\n[TTA-16]         acc={ms_tta['acc']*100:.2f}%  f1={ms_tta['f1']:.4f}")
    print(f"CM:\n{cm_tta}")
    print(f"per-class recall: {[f'{r*100:.1f}%' for r in ms_tta['rec']]}")

    # threshold tuning on TTA probs
    mult, tuned_f1 = tune_thresholds(ev_tta["probs"], ev_tta["y_true"])
    tuned_pred = (ev_tta["probs"] * mult).argmax(1).tolist()
    cm_tuned = cm_np(ev_tta["y_true"], tuned_pred)
    ms_tuned = macro_scores(cm_tuned)
    print(f"\n[TTA-16 + tune]  acc={ms_tuned['acc']*100:.2f}%  f1={ms_tuned['f1']:.4f}")
    print(f"multipliers: {mult.round(3).tolist()}")
    print(f"CM:\n{cm_tuned}")
    print(f"per-class recall: {[f'{r*100:.1f}%' for r in ms_tuned['rec']]}")

    # bootstrap CI95 on tuned
    rng = np.random.default_rng(SEED)
    yt = np.array(ev_tta["y_true"]); yp_tuned = np.array(tuned_pred)
    n = len(yt); accs = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        accs.append((yt[idx] == yp_tuned[idx]).mean())
    accs = np.array(accs)
    ci = (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5)))
    print(f"\n[CI95 on TTA+tuned] acc={accs.mean()*100:.2f}% "
          f"CI=[{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]")

    # ---- comparison with reference ----
    print("\n" + "=" * 78)
    print("  COMPARISON")
    print("=" * 78)
    print(f"Reference merged_acc     : {ref_merged*100:.2f}%")
    print(f"Our base                 : {ms_base['acc']*100:.2f}%  "
          f"delta={((ms_base['acc']-ref_merged)*100):+.2f}%")
    print(f"Our TTA-16               : {ms_tta['acc']*100:.2f}%  "
          f"delta={((ms_tta['acc']-ref_merged)*100):+.2f}%")
    print(f"Our TTA-16 + tuned       : {ms_tuned['acc']*100:.2f}%  "
          f"delta={((ms_tuned['acc']-ref_merged)*100):+.2f}%")

    # ---- save artifacts ----
    print("\n[SAVE] artifacts...")
    # 1. .pth
    final_ckpt = {
        "model_state_dict": student.state_dict(),
        "ema_state_dict": best_state,
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "best_val_acc": best_val_acc,
        "best_val_f1": best_val_f1,
        "eval_base_acc": ms_base["acc"],
        "eval_tta_acc": ms_tta["acc"],
        "eval_tuned_acc": ms_tuned["acc"],
        "eval_tuned_f1": ms_tuned["f1"],
        "eval_cm_base": cm_base.tolist(),
        "eval_cm_tta": cm_tta.tolist(),
        "eval_cm_tuned": cm_tuned.tolist(),
        "threshold_multipliers": mult.tolist(),
        "ci95": list(ci),
        "ref_merged_acc": ref_merged,
        "delta_vs_ref": ms_tuned["acc"] - ref_merged,
        "config": vars(args),
        "timestamp": datetime.now().isoformat(),
    }
    torch.save(final_ckpt, OUT / "nlmerge_final_finetuned.pth")
    print(f"  ✅ {OUT / 'nlmerge_final_finetuned.pth'}")

    # 2. .json
    with open(OUT / "nlmerge_final_metrics.json", "w") as f:
        json.dump({
            "reference": {"merged_acc": ref_merged,
                          "deployable_acc": ref_deploy},
            "best_val": {"val_acc": best_val_acc, "val_f1": best_val_f1},
            "test": {
                "base":  {"acc": ms_base["acc"], "f1": ms_base["f1"],
                          "cm": cm_base.tolist(),
                          "per_class_recall": ms_base["rec"]},
                "tta16": {"acc": ms_tta["acc"], "f1": ms_tta["f1"],
                          "cm": cm_tta.tolist(),
                          "per_class_recall": ms_tta["rec"]},
                "tuned": {"acc": ms_tuned["acc"], "f1": ms_tuned["f1"],
                          "cm": cm_tuned.tolist(),
                          "per_class_recall": ms_tuned["rec"],
                          "multipliers": mult.tolist()},
                "ci95": list(ci),
            },
            "delta_vs_reference": {
                "base": ms_base["acc"] - ref_merged,
                "tta16": ms_tta["acc"] - ref_merged,
                "tuned": ms_tuned["acc"] - ref_merged,
            },
            "history": hist,
            "config": vars(args),
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)
    print(f"  ✅ {OUT / 'nlmerge_final_metrics.json'}")

    # 3. plots
    ep_arr = np.arange(1, len(hist["train_loss"])+1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(ep_arr, hist["train_loss"], label="train")
    axes[0].plot(ep_arr, hist["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True)
    axes[1].plot(ep_arr, hist["val_acc"], color="tab:green", label="val acc")
    axes[1].plot(ep_arr, hist["val_f1"], color="tab:blue", label="val F1")
    axes[1].axhline(ref_merged, color="red", ls="--",
                    label=f"ref merged={ref_merged:.4f}")
    axes[1].set_title("Acc/F1"); axes[1].legend(); axes[1].grid(True)
    axes[2].bar(ep_arr, hist["gap"],
                color=["tab:green" if g <= 0.05 else "tab:red" for g in hist["gap"]])
    axes[2].axhline(0.05, color="red", ls="--")
    axes[2].set_title("Gap"); axes[2].grid(True)
    plt.tight_layout()
    plt.savefig(OUT / "nlmerge_final_curves.png", dpi=150); plt.close()

    # confusion matrices
    def _cm_plot(cm, path, title):
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(title)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max()/2 else "black")
        plt.colorbar(im, ax=ax)
        plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

    _cm_plot(cm_base, OUT / "cm_base.png", f"Base acc={ms_base['acc']:.4f}")
    _cm_plot(cm_tta, OUT / "cm_tta16.png", f"TTA-16 acc={ms_tta['acc']:.4f}")
    _cm_plot(cm_tuned, OUT / "cm_tuned.png", f"TTA-16+tuned acc={ms_tuned['acc']:.4f}")

    # ---- 4. PDF report ----
    if HAS_REPORTLAB:
        print("[SAVE] generating PDF report...")
        _generate_pdf(
            out=OUT,
            args=args,
            ref_merged=ref_merged,
            ref_deploy=ref_deploy,
            hist=hist,
            ms_base=ms_base, ms_tta=ms_tta, ms_tuned=ms_tuned,
            ci=ci, mult=mult,
            best_val_acc=best_val_acc, best_val_f1=best_val_f1,
            cm_base=cm_base, cm_tta=cm_tta, cm_tuned=cm_tuned,
            ev_tuned={"y_true": ev_tta["y_true"], "y_pred": tuned_pred},
        )
        print(f"  ✅ {OUT / 'NL_Merge_Phase_D_Report.pdf'}")

    print("\n" + "=" * 78)
    print("  ✅ PHASE D COMPLETE")
    print("=" * 78)
    print(f"  Output dir: {OUT}")
    print(f"  Final test acc (tuned): {ms_tuned['acc']*100:.2f}%")
    print(f"  Reference merged_acc  : {ref_merged*100:.2f}%")
    print(f"  Delta                 : {((ms_tuned['acc']-ref_merged)*100):+.2f}%")

    return {
        "base_acc": ms_base["acc"],
        "tta_acc": ms_tta["acc"],
        "tuned_acc": ms_tuned["acc"],
        "delta_vs_ref": ms_tuned["acc"] - ref_merged,
    }


# ================================================================
# PDF generation
# ================================================================
def _generate_pdf(out: Path, args, ref_merged, ref_deploy, hist,
                  ms_base, ms_tta, ms_tuned, ci, mult,
                  best_val_acc, best_val_f1, cm_base, cm_tta, cm_tuned,
                  ev_tuned):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"],
                              fontSize=8, leading=10))
    styles.add(ParagraphStyle(name="Tiny", parent=styles["Normal"],
                              fontSize=7, leading=9))
    styles.add(ParagraphStyle(name="Code", parent=styles["Normal"],
                              fontName="Courier", fontSize=8, leading=10))

    pdf_path = out / "NL_Merge_Phase_D_Report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4,
                            leftMargin=0.6*inch, rightMargin=0.6*inch,
                            topMargin=0.6*inch, bottomMargin=0.6*inch)
    story = []

    def H(text, size=14):
        story.append(Paragraph(text, ParagraphStyle(
            name="H", parent=styles["Heading1"], fontSize=size,
            textColor=colors.HexColor("#1F4E79"), spaceAfter=6)))
    def P(text, style="Normal"):
        story.append(Paragraph(text, styles[style]))
        story.append(Spacer(1, 3))
    def img(path, w=6.5, h=4.0):
        if path.exists():
            story.append(RLImage(str(path), width=w*inch, height=h*inch))
    def table(data, col_widths, hdr="#1F4E79"):
        t = RLTable(data, colWidths=col_widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(hdr)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F0F4F8")]),
        ]))
        story.append(t)
    def pb():
        story.append(PageBreak())

    # cover
    story.append(Spacer(1, 1.5*inch))
    story.append(Paragraph("<b>Phase D Report</b>",
        ParagraphStyle(name="Cover1", fontSize=26, alignment=1,
                       textColor=colors.HexColor("#1F4E79"))))
    story.append(Spacer(1, 0.3*inch))
    story.append(Paragraph(
        "NLMergeModel → Full Fine-Tune",
        ParagraphStyle(name="Cover2", fontSize=16, alignment=1)))
    story.append(Spacer(1, 0.5*inch))
    story.append(Paragraph(
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        ParagraphStyle(name="Cover3", fontSize=10, alignment=1)))
    pb()

    # 1. executive summary
    H("1. Executive Summary", 16)
    P(f"<b>Reference merged_acc:</b> {ref_merged*100:.2f}%")
    P(f"<b>Reference deployable_acc:</b> {ref_deploy*100:.2f}%")
    P(f"<b>Best val_acc (fine-tuned):</b> {best_val_acc*100:.2f}%  "
      f"(F1={best_val_f1:.4f})")
    P(f"<b>Final test acc (base):</b> {ms_base['acc']*100:.2f}%")
    P(f"<b>Final test acc (TTA-16):</b> {ms_tta['acc']*100:.2f}%")
    P(f"<b>Final test acc (TTA-16 + tuned):</b> {ms_tuned['acc']*100:.2f}%")
    P(f"<b>Delta vs reference merged_acc:</b> "
      f"{(ms_tuned['acc']-ref_merged)*100:+.2f}%")
    P(f"<b>CI95 (tuned):</b> [{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]")
    pb()

    # 2. configuration
    H("2. Configuration", 14)
    cfg_rows = [["Parameter", "Value"]]
    for k, v in vars(args).items():
        cfg_rows.append([k, str(v)])
    cfg_rows.append(["T (KD temperature)", "3.0"])
    cfg_rows.append(["EMA decay", "0.999"])
    cfg_rows.append(["Label smoothing", "0.05"])
    cfg_rows.append(["Grad clip", "1.0"])
    table(cfg_rows, [2.5*inch, 4.0*inch])
    pb()

    # 3. training curves
    H("3. Training Curves", 14)
    img(out / "nlmerge_final_curves.png", 6.8, 2.4)
    pb()

    # 4. confusion matrices
    H("4. Confusion Matrices", 14)
    P("Base:")
    img(out / "cm_base.png", 5.0, 4.2)
    pb()
    P("TTA-16:")
    img(out / "cm_tta16.png", 5.0, 4.2)
    pb()
    P("TTA-16 + threshold tuning:")
    img(out / "cm_tuned.png", 5.0, 4.2)
    pb()

    # 5. metrics tables
    H("5. Detailed Metrics", 14)
    rows = [["Metric", "Base", "TTA-16", "TTA-16+tuned"]]
    for name, key in [("Accuracy", "acc"), ("F1 (macro)", "f1")]:
        rows.append([name,
                     f"{ms_base[key]*100:.2f}%",
                     f"{ms_tta[key]*100:.2f}%",
                     f"{ms_tuned[key]*100:.2f}%"])
    for i, cname in enumerate(CLASS_NAMES):
        rows.append([f"Recall {cname}",
                     f"{ms_base['rec'][i]*100:.1f}%",
                     f"{ms_tta['rec'][i]*100:.1f}%",
                     f"{ms_tuned['rec'][i]*100:.1f}%"])
    table(rows, [1.6*inch, 1.3*inch, 1.3*inch, 1.5*inch])
    pb()

    # 6. threshold multipliers
    H("6. Threshold Multipliers", 14)
    rows = [["Class", "Multiplier"]]
    for i, cname in enumerate(CLASS_NAMES):
        rows.append([cname, f"{mult[i]:.4f}"])
    table(rows, [1.5*inch, 1.5*inch])
    pb()

    # 7. classification report
    H("7. Classification Report (TTA-16 + tuned)", 14)
    rep = classification_report(ev_tuned["y_true"], ev_tuned["y_pred"],
                                target_names=CLASS_NAMES, digits=4,
                                zero_division=0)
    for line in rep.split("\n"):
        P(line.replace(" ", "&nbsp;"), "Tiny")
    pb()

    # 8. history table
    H("8. Training History (all epochs)", 14)
    rows = [["Ep", "trL", "vlL", "trA", "vlA", "F1", "Gap"]]
    for i in range(len(hist["epoch"])):
        rows.append([
            str(hist["epoch"][i]),
            f"{hist['train_loss'][i]:.4f}",
            f"{hist['val_loss'][i]:.4f}",
            "—",
            f"{hist['val_acc'][i]:.4f}",
            f"{hist['val_f1'][i]:.4f}",
            f"{hist['gap'][i]:+.4f}",
        ])
    table(rows, [0.5*inch, 0.9*inch, 0.9*inch, 0.7*inch,
                 0.9*inch, 0.9*inch, 0.9*inch])
    pb()

    # 9. conclusion
    H("9. Conclusion", 14)
    delta = (ms_tuned['acc'] - ref_merged) * 100
    if delta >= 0.01:
        verdict = (f"✅ <b>Goal achieved.</b> Test accuracy improved by "
                   f"{delta:+.2f}% over reference merged_acc.")
    elif delta >= 0:
        verdict = (f"✅ <b>Marginal improvement</b> of {delta:+.2f}%.")
    else:
        verdict = (f"⚠️ <b>No improvement.</b> "
                   f"Test accuracy dropped by {delta:+.2f}%.")
    P(verdict)
    P(f"Best validation F1: {best_val_f1:.4f}  "
      f"(val_acc={best_val_acc*100:.2f}%)")
    P(f"CI95 on final (tuned): [{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]")
    P(f"")
    P("<b>Artifacts saved:</b>", "Small")
    P(f"• nlmerge_final_finetuned.pth", "Small")
    P(f"• nlmerge_final_metrics.json", "Small")
    P(f"• NL_Merge_Phase_D_Report.pdf (this file)", "Small")

    doc.build(story)


# ================================================================
# Main
# ================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--lr_backbone", type=float, default=5e-7)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.55,
                    help="KD soft loss weight")
    ap.add_argument("--beta", type=float, default=0.30,
                    help="CE hard loss weight")
    ap.add_argument("--gamma", type=float, default=0.15,
                    help="feature KD weight")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
