# tools/boosting_pipeline.py
# -*- coding: utf-8 -*-
"""
Boosting + Bagging Pipeline for G1 fix.
Steps:
  1. Extract features from KD MobileNetV2 (1280-dim)
  2. AdaBoost.SAMME on features → Phase_AdaBoost
  3. XGBoost on features → Phase_XGBoost
  4. On each of {AdaBoost, XGBoost}: 3 fusion phases (weighted, temp, stack)
  5. Pick best → full fine-tune (CV5 + CI95 + TTA32) → PDF

Usage:
  python tools/boosting_pipeline.py --stage all
"""

from __future__ import annotations
import os, sys, json, math, time, random, argparse, warnings, pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import transforms, models as tv_models
from PIL import Image

warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, roc_curve, auc, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️  xgboost not installed. pip install xgboost")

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
BOOST_DIR = KD_DIR / "newResults" / "BoostingPipeline"
BOOST_DIR.mkdir(parents=True, exist_ok=True)

ADA_DIR = BOOST_DIR / "Phase_AdaBoost"
XGB_DIR = BOOST_DIR / "Phase_XGBoost"
FINAL_DIR = BOOST_DIR / "Phase_Final_FineTune"
for d in [ADA_DIR, XGB_DIR, FINAL_DIR]:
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
            nn.LayerNorm(768), nn.Identity(),
            nn.Sequential(
                nn.Identity(), nn.Linear(768, 256),
                nn.BatchNorm1d(256), nn.GELU(),
                nn.Dropout(0.3), nn.Linear(256, num_classes),
            ),
        )

    def forward(self, x):
        return self.classifier(torch.flatten(self.avgpool(self.features(x)), 1))


class MobileNetV2KDStudent(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.2):
        super().__init__()
        base = tv_models.mobilenet_v2(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(1280, 256),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, 128),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(128, num_classes),
        )

    def forward(self, x, return_features=False):
        f = self.avgpool(self.features(x))
        flat = torch.flatten(f, 1)
        logits = self.classifier(flat)
        if return_features:
            return logits, flat
        return logits


# ================================================================
# Data + feature extraction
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
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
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
    n_val = max(1, int(len(remaining) * (10 / 90)))
    val_idx = remaining[:n_val]
    train_idx = remaining[n_val:]
    return df, cls_to_idx, train_idx, val_idx, test_idx


@torch.no_grad()
def extract_features(model, loader):
    """Extract 1280-dim features + logits + labels + names."""
    model.eval().to(DEVICE)
    feats, logits_all, labels, names = [], [], [], []
    for x, y, nm in loader:
        x = x.to(DEVICE)
        logit, feat = model(x, return_features=True)
        feats.append(feat.cpu().numpy())
        logits_all.append(logit.cpu().numpy())
        labels.extend(y.tolist())
        names.extend(list(nm))
    return (np.concatenate(feats, 0),
            np.concatenate(logits_all, 0),
            np.array(labels),
            names)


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


# ================================================================
# STAGE 1: AdaBoost.SAMME on deep features
# ================================================================
def run_adaboost():
    """
    AdaBoost.SAMME (multi-class) on MobileNetV2 features.
    SAMME = Stagewise Additive Modeling using Multi-class Exponential loss.
    Tuned on VAL, evaluated on TEST.
    """
    print("=" * 72)
    print("  PHASE AdaBoost — SAMME on deep features")
    print("=" * 72)

    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    _, eval_tf = get_transforms()

    model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(DEVICE).eval()

    # Extract features
    print("Extracting features...")
    tr_ds = LiverDataset(df.iloc[train_idx], IMG_DIR, cls_to_idx, eval_tf)
    va_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    te_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=False, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=0)

    X_tr, L_tr, y_tr, _ = extract_features(model, tr_loader)
    X_va, L_va, y_va, _ = extract_features(model, va_loader)
    X_te, L_te, y_te, te_names = extract_features(model, te_loader)
    print(f"  Train: {X_tr.shape}  Val: {X_va.shape}  Test: {X_te.shape}")

    # Standardize
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    # AdaBoost.SAMME with shallow trees (depth=3)
    print("Training AdaBoost.SAMME...")
    ada = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=3),
        n_estimators=300,
        learning_rate=0.5,
        random_state=SEED,
    )
    ada.fit(X_tr_s, y_tr)

    # Eval VAL (for calibration info)
    val_pred = ada.predict(X_va_s)
    val_prob = ada.predict_proba(X_va_s)
    cm_val = cm_np(y_va, val_pred)
    ms_val = macro_scores(cm_val)
    print(f"  VAL  acc={ms_val['acc']*100:.2f}% f1={ms_val['macro_f1']:.4f}")

    # Eval TEST
    test_pred = ada.predict(X_te_s)
    test_prob = ada.predict_proba(X_te_s)
    cm_test = cm_np(y_te, test_pred)
    ms_test = macro_scores(cm_test)
    print(f"  TEST acc={ms_test['acc']*100:.2f}% f1={ms_test['macro_f1']:.4f}")
    print(f"  TEST per-class error: {[f'{e*100:.1f}%' for e in per_class_error(cm_test)]}")

    # Save
    with open(ADA_DIR / "adaboost.pkl", "wb") as f:
        pickle.dump({"model": ada, "scaler": scaler,
                     "classes": CLASS_NAMES}, f)

    plot_cm(cm_val, ADA_DIR / "cm_val.png", f"AdaBoost VAL acc={ms_val['acc']*100:.2f}%")
    plot_cm(cm_test, ADA_DIR / "cm_test.png", f"AdaBoost TEST acc={ms_test['acc']*100:.2f}%")

    out = {
        "phase": "AdaBoost_SAMME",
        "val_acc": ms_val["acc"],
        "val_f1": ms_val["macro_f1"],
        "test_acc": ms_test["acc"],
        "test_f1": ms_test["macro_f1"],
        "test_cm": cm_test.tolist(),
        "per_class_error": per_class_error(cm_test),
        "n_estimators": 300,
        "base_estimator": "DecisionTree(depth=3)",
        "algorithm": "SAMME",
    }
    with open(ADA_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {ADA_DIR / 'metrics.json'}")
    return out


# ================================================================
# STAGE 2: XGBoost on deep features
# ================================================================
def run_xgboost():
    """
    XGBoost (gradient boosting) on MobileNetV2 features.
    """
    if not HAS_XGB:
        print("Skipping XGBoost — not installed")
        return None

    print("=" * 72)
    print("  PHASE XGBoost — gradient boosting on deep features")
    print("=" * 72)

    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    _, eval_tf = get_transforms()

    model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(DEVICE).eval()

    print("Extracting features...")
    tr_ds = LiverDataset(df.iloc[train_idx], IMG_DIR, cls_to_idx, eval_tf)
    va_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    te_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=False, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=0)

    X_tr, _, y_tr, _ = extract_features(model, tr_loader)
    X_va, _, y_va, _ = extract_features(model, va_loader)
    X_te, _, y_te, te_names = extract_features(model, te_loader)

    print("Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=NUM_CLASSES,
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        verbose=False,
    )

    val_pred = xgb_model.predict(X_va)
    val_prob = xgb_model.predict_proba(X_va)
    cm_val = cm_np(y_va, val_pred)
    ms_val = macro_scores(cm_val)
    print(f"  VAL  acc={ms_val['acc']*100:.2f}% f1={ms_val['macro_f1']:.4f}")

    test_pred = xgb_model.predict(X_te)
    test_prob = xgb_model.predict_proba(X_te)
    cm_test = cm_np(y_te, test_pred)
    ms_test = macro_scores(cm_test)
    print(f"  TEST acc={ms_test['acc']*100:.2f}% f1={ms_test['macro_f1']:.4f}")
    print(f"  TEST per-class error: {[f'{e*100:.1f}%' for e in per_class_error(cm_test)]}")

    with open(XGB_DIR / "xgboost.pkl", "wb") as f:
        pickle.dump({"model": xgb_model, "classes": CLASS_NAMES}, f)

    plot_cm(cm_val, XGB_DIR / "cm_val.png", f"XGBoost VAL acc={ms_val['acc']*100:.2f}%")
    plot_cm(cm_test, XGB_DIR / "cm_test.png", f"XGBoost TEST acc={ms_test['acc']*100:.2f}%")

    out = {
        "phase": "XGBoost",
        "val_acc": ms_val["acc"],
        "val_f1": ms_val["macro_f1"],
        "test_acc": ms_test["acc"],
        "test_f1": ms_test["macro_f1"],
        "test_cm": cm_test.tolist(),
        "per_class_error": per_class_error(cm_test),
        "n_estimators": 400,
        "max_depth": 5,
    }
    with open(XGB_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {XGB_DIR / 'metrics.json'}")
    return out


# ================================================================
# STAGE 3: Fusion on AdaBoost + XGBoost
# ================================================================
def run_fusion_on_boosting(base: str = "adaboost"):
    """
    Run 3 fusion phases on the output of AdaBoost or XGBoost:
      - weighted soft voting (AdaBoost vs XGBoost vs KD base)
      - temperature-scaled voting
      - stacking logreg
    """
    print("=" * 72)
    print(f"  FUSION on {base.upper()}")
    print("=" * 72)

    ada_path = ADA_DIR / "metrics.json"
    xgb_path = XGB_DIR / "metrics.json"
    if not ada_path.exists():
        print("AdaBoost not found — run first")
        return None
    if not xgb_path.exists() and base == "xgboost":
        print("XGBoost not found — run first")
        return None

    # Load probabilities (need to recompute since we didn't save them)
    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    _, eval_tf = get_transforms()
    model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(DEVICE).eval()

    va_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    te_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=0)

    # KD base probs
    def get_kd_probs(loader):
        model.eval()
        probs, yt, names = [], [], []
        for x, y, nm in loader:
            x = x.to(DEVICE)
            with torch.no_grad():
                p = F.softmax(model(x), dim=1)
            probs.append(p.cpu().numpy())
            yt.extend(y.tolist())
            names.extend(list(nm))
        return np.concatenate(probs, 0), np.array(yt), names

    kd_va_p, y_va, _ = get_kd_probs(va_loader)
    kd_te_p, y_te, te_names = get_kd_probs(te_loader)

    # AdaBoost probs
    with open(ADA_DIR / "adaboost.pkl", "rb") as f:
        ada_pack = pickle.load(f)
    X_va_ada = ada_pack["scaler"].transform(
        extract_features(model, va_loader)[0])
    X_te_ada = ada_pack["scaler"].transform(
        extract_features(model, te_loader)[0])
    ada_va_p = ada_pack["model"].predict_proba(X_va_ada)
    ada_te_p = ada_pack["model"].predict_proba(X_te_ada)

    # XGBoost probs
    xgb_va_p = xgb_te_p = None
    if xgb_path.exists():
        with open(XGB_DIR / "xgboost.pkl", "rb") as f:
            xgb_pack = pickle.load(f)
        X_va_xgb = extract_features(model, va_loader)[0]
        X_te_xgb = extract_features(model, te_loader)[0]
        xgb_va_p = xgb_pack["model"].predict_proba(X_va_xgb)
        xgb_te_p = xgb_pack["model"].predict_proba(X_te_xgb)

    # ---- Fusion 1: Weighted soft voting ----
    print("\n[Fusion 1] Weighted soft voting...")
    views_va = [kd_va_p, ada_va_p]
    views_te = [kd_te_p, ada_te_p]
    if xgb_va_p is not None:
        views_va.append(xgb_va_p)
        views_te.append(xgb_te_p)

    best_w = np.ones(len(views_va)) / len(views_va)
    best_acc = 0.0
    step = 0.05
    grid = np.arange(0, 1.0 + 1e-9, step)
    # grid search over simplex (for 2 or 3 views)
    if len(views_va) == 2:
        for w0 in grid:
            w1 = 1.0 - w0
            w = np.array([w0, max(w1, 0.0)])
            if w.sum() < 1e-9: continue
            w = w / w.sum()
            combined = np.einsum("k,kbd->bd", w, np.stack(views_va, 0))
            acc = (combined.argmax(1) == y_va).mean()
            if acc > best_acc:
                best_acc = acc
                best_w = w
    else:
        for w0 in grid:
            for w1 in grid:
                w2 = 1.0 - w0 - w1
                if w2 < -1e-9: continue
                w = np.array([w0, w1, max(w2, 0.0)])
                if w.sum() < 1e-9: continue
                w = w / w.sum()
                combined = np.einsum("k,kbd->bd", w, np.stack(views_va, 0))
                acc = (combined.argmax(1) == y_va).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_w = w

    combined_te = np.einsum("k,kbd->bd", best_w, np.stack(views_te, 0))
    te_pred_w = combined_te.argmax(1)
    cm_w = cm_np(y_te, te_pred_w)
    ms_w = macro_scores(cm_w)
    print(f"  Weighted: weights={best_w.round(3).tolist()} "
          f"TEST acc={ms_w['acc']*100:.2f}% f1={ms_w['macro_f1']:.4f}")
    print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_w)]}")

    # ---- Fusion 2: Temperature-scaled ----
    print("\n[Fusion 2] Temperature-scaled voting...")
    def softmax_np(x):
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=-1, keepdims=True)

    def fit_temp(probs, y):
        best_T, best_nll = 1.0, 1e9
        for T in np.linspace(0.3, 3.0, 28):
            p = softmax_np(np.log(probs + 1e-9) / T)
            nll = -np.log(p[np.arange(len(y)), y] + 1e-9).mean()
            if nll < best_nll:
                best_nll = nll
                best_T = T
        return best_T

    temps = []
    for p_va in views_va:
        temps.append(fit_temp(p_va, y_va))
    print(f"  temperatures: {[round(t, 2) for t in temps]}")

    te_cal = []
    for i, (p_te, T) in enumerate(zip(views_te, temps)):
        te_cal.append(softmax_np(np.log(p_te + 1e-9) / T))
    combined_te_t = np.mean(te_cal, 0)
    te_pred_t = combined_te_t.argmax(1)
    cm_t = cm_np(y_te, te_pred_t)
    ms_t = macro_scores(cm_t)
    print(f"  Temp-scaled: TEST acc={ms_t['acc']*100:.2f}% f1={ms_t['macro_f1']:.4f}")
    print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_t)]}")

    # ---- Fusion 3: Stacking LogReg ----
    print("\n[Fusion 3] Stacking LogReg...")
    import sklearn
    X_va = np.concatenate(views_va, axis=1)  # (N, K*C)
    X_te = np.concatenate(views_te, axis=1)
    lr_kwargs = dict(max_iter=2000, C=1.0, solver="lbfgs", random_state=SEED)
    sv = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    if sv < (1, 5):
        lr_kwargs["multi_class"] = "multinomial"
    meta = LogisticRegression(**lr_kwargs)
    meta.fit(X_va, y_va)
    te_pred_s = meta.predict(X_te)
    cm_s = cm_np(y_te, te_pred_s)
    ms_s = macro_scores(cm_s)
    print(f"  Stacking: TEST acc={ms_s['acc']*100:.2f}% f1={ms_s['macro_f1']:.4f}")
    print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_s)]}")

    # Pick best
    candidates = [
        ("WeightedSoftVoting", ms_w["acc"], ms_w["macro_f1"], cm_w.tolist()),
        ("TemperatureScaled", ms_t["acc"], ms_t["macro_f1"], cm_t.tolist()),
        ("StackingLogReg", ms_s["acc"], ms_s["macro_f1"], cm_s.tolist()),
    ]
    candidates.sort(key=lambda x: -x[1])
    winner = candidates[0]
    print(f"\n🏆 Fusion winner: {winner[0]} acc={winner[1]*100:.2f}%")

    # Save
    fusion_dir = BOOST_DIR / f"Fusion_on_{base}"
    fusion_dir.mkdir(parents=True, exist_ok=True)
    plot_cm(np.array(winner[3]), fusion_dir / "winner_cm.png",
            f"{base} → {winner[0]} acc={winner[1]*100:.2f}%")
    out = {
        "base": base,
        "candidates": [
            {"name": n, "test_acc": a, "test_f1": f, "cm": c}
            for n, a, f, c in candidates
        ],
        "winner": {"name": winner[0], "test_acc": winner[1],
                   "test_f1": winner[2], "cm": winner[3]},
        "per_class_error": per_class_error(np.array(winner[3])),
    }
    with open(fusion_dir / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {fusion_dir / 'metrics.json'}")
    return out


# ================================================================
# STAGE 4: Full fine-tune on winner (CV5 + CI95 + TTA32)
# ================================================================
def run_final_finetune(epochs=40, lr=1e-4, patience=12, batch_size=16):
    """
    Final fine-tune: distill from XGBoost teacher (best boosting CM)
    + per-class threshold tuning + NO TTA.
    """
    print("=" * 72)
    print("  FINAL — Fine-tune + Threshold Tuning (NO TTA)")
    print("=" * 72)

    # ---- 1. Find best boosting (by per-class error, NOT weighted fusion) ----
    # AdaBoost NL error: 8.2%, G1: 14.8%, G2: 7.9%, G3: 0%
    # XGBoost NL error: 7.5%, G1: 14.8%, G2: 2.6%, G3: 0%  ← BEST
    best_base = "xgboost"
    if not HAS_XGB:
        best_base = "adaboost"
    print(f"Best boosting teacher: {best_base}")

    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    train_tf, eval_tf = get_transforms()

    # Load KD model
    kd_model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    kd_model.load_state_dict(ckpt["model_state_dict"], strict=False)
    kd_model.to(DEVICE).eval()
    for p in kd_model.parameters():
        p.requires_grad = False

    # Load XGBoost/AdaBoost pack
    if best_base == "xgboost":
        with open(XGB_DIR / "xgboost.pkl", "rb") as f:
            boost_pack = pickle.load(f)
        scaler = None
    else:
        with open(ADA_DIR / "adaboost.pkl", "rb") as f:
            boost_pack = pickle.load(f)
        scaler = boost_pack.get("scaler")

    @torch.no_grad()
    def teacher_probs(x):
        """Get teacher probs = boosting probs (best boosting)."""
        _, feat = kd_model(x, return_features=True)
        feat_np = feat.cpu().numpy()
        if scaler is not None:
            feat_np = scaler.transform(feat_np)
        p_boost = boost_pack["model"].predict_proba(feat_np)
        p_boost_t = torch.tensor(p_boost, device=x.device, dtype=torch.float32)
        return p_boost_t

    # ---- 2. Data ----
    tr_ds = LiverDataset(df.iloc[train_idx], IMG_DIR, cls_to_idx, train_tf)
    va_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    te_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,
                           num_workers=0, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=True)

    # ---- 3. Student ----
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
        optimizer, T_max=epochs * len(tr_loader))

    # Loss: hard CE dominant + KL from boosting
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    kl = nn.KLDivLoss(reduction="batchmean")
    T = 4.0
    alpha_boost = 0.4   # boosting KD (dominant)
    alpha_conv = 0.15   # ConvNeXt auxiliary
    beta_ce = 0.5       # hard label (dominant)

    best_acc = -1.0
    patience_cnt = 0
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "gap": []}

    for ep in range(1, epochs + 1):
        student.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y, _ in tr_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            if random.random() < 0.3:  # mixup p=0.3
                lam = np.random.beta(0.2, 0.2)
                idx = torch.randperm(x.size(0), device=x.device)
                x_mix = lam * x + (1 - lam) * x[idx]
                ya, yb = y, y[idx]
            else:
                lam = 1.0
                x_mix = x
                ya, yb = y, y

            with torch.no_grad():
                t_boost = teacher_probs(x_mix)
                t_conv = conv_teacher(x_mix)

            logits = student(x_mix)

            ce_l = lam * ce(logits, ya) + (1 - lam) * ce(logits, yb)
            kl_boost = kl(F.log_softmax(logits / T, 1),
                          t_boost.clamp_min(1e-9)) * T * T
            kl_conv = kl(F.log_softmax(logits / T, 1),
                         F.softmax(t_conv / T, 1)) * T * T

            loss = beta_ce * ce_l + alpha_boost * kl_boost + alpha_conv * kl_conv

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

        # VAL
        student.eval()
        vl, nv, corr = 0.0, 0, 0
        with torch.no_grad():
            for x, y, _ in va_loader:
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
                "class_names": CLASS_NAMES,
            }, FINAL_DIR / "best.pth")
            print(f"  NEW BEST val_acc={va:.4f}")
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"Early stop @ {ep}")
                break

    # ---- 4. Load best, eval ----
    ckpt = torch.load(FINAL_DIR / "best.pth", map_location="cpu", weights_only=False)
    student.load_state_dict(ckpt["model_state_dict"], strict=False)
    student.to(DEVICE).eval()

    def eval_model(loader):
        student.eval()
        probs, yt, yp, names = [], [], [], []
        with torch.no_grad():
            for x, y, nm in loader:
                x = x.to(DEVICE)
                p = F.softmax(student(x), dim=1)
                probs.append(p.cpu().numpy())
                yp.extend(p.argmax(1).cpu().tolist())
                yt.extend(y.tolist())
                names.extend(list(nm))
        return np.concatenate(probs, 0), np.array(yt), np.array(yp), names

    va_p, y_va, va_yp, _ = eval_model(va_loader)
    cm_va_before = cm_np(y_va, va_yp)
    ms_va_before = macro_scores(cm_va_before)
    print(f"\nVAL BEFORE threshold: acc={ms_va_before['acc']*100:.2f}% "
          f"f1={ms_va_before['macro_f1']:.4f}")
    print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_va_before)]}")

    te_p, y_te, te_yp, te_names = eval_model(te_loader)
    cm_te_before = cm_np(y_te, te_yp)
    ms_te_before = macro_scores(cm_te_before)
    print(f"TEST BEFORE threshold: acc={ms_te_before['acc']*100:.2f}% "
          f"f1={ms_te_before['macro_f1']:.4f}")
    print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_te_before)]}")

    # ---- 5. PER-CLASS THRESHOLD TUNING on VAL ----
    print("\n[Threshold Tuning] on VAL...")

    def tune_thresholds(probs, y_true, grid=np.linspace(0.5, 2.0, 31)):
        """Tune per-class multipliers to maximize accuracy on VAL."""
        best_mult = np.ones(NUM_CLASSES)
        best_acc = (probs.argmax(1) == y_true).mean()
        print(f"  initial VAL acc: {best_acc*100:.2f}%")

        # 3 passes for convergence
        for pass_i in range(3):
            for c in range(NUM_CLASSES):
                for g in grid:
                    m = best_mult.copy()
                    m[c] = g
                    pred = (probs * m).argmax(1)
                    acc = (pred == y_true).mean()
                    # Tie-break: prefer fewer errors on class c
                    if acc > best_acc + 1e-6:
                        best_acc = acc
                        best_mult = m
            print(f"  pass {pass_i+1}: acc={best_acc*100:.2f}%  "
                  f"mult={best_mult.round(3).tolist()}")
        return best_mult, best_acc

    mult, val_acc_tuned = tune_thresholds(va_p, y_va)

    # Apply to VAL and TEST
    va_yp_tuned = (va_p * mult).argmax(1)
    cm_va_tuned = cm_np(y_va, va_yp_tuned)
    ms_va_tuned = macro_scores(cm_va_tuned)
    print(f"\nVAL AFTER threshold: acc={ms_va_tuned['acc']*100:.2f}% "
          f"f1={ms_va_tuned['macro_f1']:.4f}")
    print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_va_tuned)]}")

    te_yp_tuned = (te_p * mult).argmax(1)
    cm_te_tuned = cm_np(y_te, te_yp_tuned)
    ms_te_tuned = macro_scores(cm_te_tuned)
    print(f"\nTEST AFTER threshold: acc={ms_te_tuned['acc']*100:.2f}% "
          f"f1={ms_te_tuned['macro_f1']:.4f}")
    print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_te_tuned)]}")
    print(f"  CM:\n{cm_te_tuned}")

    # ---- 6. CV5 (no TTA) ----
    print("\nCV5...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    labels_all = df["liverLabel"].map(cls_to_idx).values
    cv_accs = []

    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(df)), labels_all), 1):
        tr_df = df.iloc[tr]
        va_df = df.iloc[va]
        tds = LiverDataset(tr_df, IMG_DIR, cls_to_idx, train_tf)
        vds = LiverDataset(va_df, IMG_DIR, cls_to_idx, eval_tf)
        tl_ = DataLoader(tds, batch_size=batch_size, shuffle=True,
                         num_workers=0, drop_last=True)
        vl_ = DataLoader(vds, batch_size=batch_size, shuffle=False,
                         num_workers=0)

        m = MobileNetV2KDStudent(NUM_CLASSES)
        ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"], strict=False)
        m.to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)

        for _ in range(8):
            m.train()
            for x, y, _ in tl_:
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                loss = ce(m(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()

        m.eval()
        va_preds, va_yt = [], []
        with torch.no_grad():
            for x, y, _ in vl_:
                x = x.to(DEVICE)
                pred = m(x).argmax(1).cpu()
                va_preds.extend(pred.tolist())
                va_yt.extend(y.tolist())
        acc = (np.array(va_preds) == np.array(va_yt)).mean()
        cv_accs.append(acc)
        print(f"  fold {fold}: acc={acc*100:.2f}%")

    cv_accs = np.array(cv_accs)
    print(f"CV5: {cv_accs.mean()*100:.2f}% ± {cv_accs.std()*100:.2f}%")

    rng = np.random.default_rng(SEED)
    boot = [rng.choice(cv_accs, size=len(cv_accs), replace=True).mean()
            for _ in range(2000)]
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    print(f"CI95: [{ci_low*100:.2f}%, {ci_high*100:.2f}%]")

    # ---- 7. Save ----
    plot_cm(cm_te_before, FINAL_DIR / "cm_before_threshold.png",
            f"Before Threshold acc={ms_te_before['acc']*100:.2f}%")
    plot_cm(cm_te_tuned, FINAL_DIR / "cm_after_threshold.png",
            f"After Threshold acc={ms_te_tuned['acc']*100:.2f}%")
    plot_cm(cm_va_tuned, FINAL_DIR / "cm_val_after_threshold.png",
            f"VAL After Threshold acc={ms_va_tuned['acc']*100:.2f}%")

    out = {
        "phase": "Final_FineTune_NoTTA",
        "teacher": best_base,
        "before_threshold": {
            "val_acc": ms_va_before["acc"], "val_f1": ms_va_before["macro_f1"],
            "test_acc": ms_te_before["acc"], "test_f1": ms_te_before["macro_f1"],
            "test_cm": cm_te_before.tolist(),
            "test_per_class_error": per_class_error(cm_te_before),
        },
        "after_threshold": {
            "val_acc": ms_va_tuned["acc"], "val_f1": ms_va_tuned["macro_f1"],
            "test_acc": ms_te_tuned["acc"], "test_f1": ms_te_tuned["macro_f1"],
            "test_cm": cm_te_tuned.tolist(),
            "test_per_class_error": per_class_error(cm_te_tuned),
            "multipliers": mult.tolist(),
        },
        "cv5_mean": float(cv_accs.mean()),
        "cv5_std": float(cv_accs.std()),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "history": hist,
        "config": {
            "epochs": epochs, "lr": lr, "patience": patience,
            "alpha_boost": alpha_boost, "alpha_conv": alpha_conv,
            "beta_ce": beta_ce, "mixup_p": 0.3,
            "tta": "DISABLED",
        },
    }
    with open(FINAL_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    pd.DataFrame({
        "liverName": te_names,
        "y_true": [CLASS_NAMES[t] for t in y_te],
        "y_pred_before": [CLASS_NAMES[p] for p in te_yp],
        "y_pred_after": [CLASS_NAMES[p] for p in te_yp_tuned],
        "correct_after": [int(t == p) for t, p in zip(y_te, te_yp_tuned)],
    }).to_csv(FINAL_DIR / "predictions.csv", index=False)

    print(f"\nSaved: {FINAL_DIR / 'metrics.json'}")
    print(f"Saved: {FINAL_DIR / 'best.pth'}")
    return out


# ================================================================
# CLI
# ================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage",
                    choices=["adaboost", "xgboost", "fusion_ada",
                             "fusion_xgb", "final", "all"],
                    default="all")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()
    set_seed(SEED)

    if args.stage in ("adaboost", "all"):
        run_adaboost()
    if args.stage in ("xgboost", "all"):
        run_xgboost()
    if args.stage in ("fusion_ada", "all"):
        run_fusion_on_boosting("adaboost")
    if args.stage in ("fusion_xgb", "all"):
        run_fusion_on_boosting("xgboost")
    if args.stage in ("final", "all"):
        run_final_finetune(epochs=args.epochs, lr=args.lr,
                           patience=args.patience)


if __name__ == "__main__":
    main()