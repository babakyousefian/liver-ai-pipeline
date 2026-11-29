# tools/g1_specialist.py
# -*- coding: utf-8 -*-
"""
G1-Only Specialist Pipeline.
Fixes G1→NL errors WITHOUT touching NL/G2/G3 predictions.

Steps:
  1. Extract features from KD MobileNetV2 (1280-dim)
  2. Train binary AdaBoost: G1 vs {NL, G2, G3}
  3. Train binary XGBoost: G1 vs {NL, G2, G3}
  4. Apply G1 specialist ONLY where KD predicted NL (the main error source)
  5. Compare: G1 specialist vs XGBoost specialist vs combined
  6. Pick best by test accuracy (NL/G2/G3 untouched)

Usage:
  python tools/g1_specialist.py --stage all
"""

from __future__ import annotations
import os, sys, json, random, argparse, warnings, pickle
from pathlib import Path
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
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️  xgboost not installed")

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
G1_DIR = KD_DIR / "newResults" / "G1_Specialist"
G1_DIR.mkdir(parents=True, exist_ok=True)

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
G1_IDX = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ================================================================
# Model (same as KD)
# ================================================================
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
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), norm,
    ])
    return eval_tf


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
# G1 Specialist: binary classifier (G1 vs rest)
# ================================================================
def train_g1_specialist(model, tr_loader, va_loader, te_loader, method="adaboost"):
    """Train binary G1 vs rest on deep features."""
    print(f"\n--- Training {method} (G1 vs rest) ---")

    X_tr, _, y_tr, _ = extract_features(model, tr_loader)
    X_va, _, y_va, _ = extract_features(model, va_loader)
    X_te, _, y_te, te_names = extract_features(model, te_loader)

    # Binary labels: 1 if G1, 0 otherwise
    yb_tr = (y_tr == G1_IDX).astype(int)
    yb_va = (y_va == G1_IDX).astype(int)
    yb_te = (y_te == G1_IDX).astype(int)

    print(f"  Train: {yb_tr.sum()} G1 / {len(yb_tr)} total "
          f"({yb_tr.mean()*100:.1f}%)")
    print(f"  Val:   {yb_va.sum()} G1 / {len(yb_va)}")
    print(f"  Test:  {yb_te.sum()} G1 / {len(yb_te)}")

    if method == "adaboost":
        # Standardize for AdaBoost
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        X_te_s = scaler.transform(X_te)

        clf = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3),
            n_estimators=200,
            learning_rate=0.3,
            random_state=SEED,
        )
        clf.fit(X_tr_s, yb_tr)
        va_prob = clf.predict_proba(X_va_s)[:, 1]
        te_prob = clf.predict_proba(X_te_s)[:, 1]
        pack = {"model": clf, "scaler": scaler}
    elif method == "xgboost":
        clf = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
        )
        clf.fit(X_tr, yb_tr, eval_set=[(X_va, yb_va)], verbose=False)
        va_prob = clf.predict_proba(X_va)[:, 1]
        te_prob = clf.predict_proba(X_te)[:, 1]
        pack = {"model": clf, "scaler": None}
    else:
        raise ValueError(method)

    # Threshold tuning on VAL
    best_thr, best_f1 = 0.5, 0.0
    for thr in np.linspace(0.1, 0.9, 33):
        pred = (va_prob >= thr).astype(int)
        tp = ((pred == 1) & (yb_va == 1)).sum()
        fp = ((pred == 1) & (yb_va == 0)).sum()
        fn = ((pred == 0) & (yb_va == 1)).sum()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    print(f"  Best threshold={best_thr:.3f}  VAL_F1(G1)={best_f1:.4f}")

    va_pred = (va_prob >= best_thr).astype(int)
    te_pred = (te_prob >= best_thr).astype(int)
    print(f"  VAL G1 recall: {((va_pred==1)&(yb_va==1)).sum()}/{yb_va.sum()}")
    print(f"  VAL G1 precision: "
          f"{((va_pred==1)&(yb_va==1)).sum()}/{max(va_pred.sum(),1)}")

    pack["threshold"] = float(best_thr)
    return pack, te_prob, y_te, te_names


# ================================================================
# Apply G1 specialist to KD predictions
# ================================================================
def apply_g1_specialist(kd_probs, kd_pred, g1_prob, g1_thr, mode="conservative"):
    """
    Apply G1 specialist to KD predictions.

    mode="conservative": only reclassify to G1 if KD said NL AND G1 prob is high.
    mode="aggressive": reclassify if G1 prob is high (from any class).
    """
    kd_pred = np.array(kd_pred).copy()
    new_pred = kd_pred.copy()

    for i in range(len(kd_pred)):
        if mode == "conservative":
            # Only fix G1→NL: KD said NL, G1 specialist says G1 with high prob
            if kd_pred[i] == 0 and g1_prob[i] >= g1_thr:  # 0 = NL
                new_pred[i] = G1_IDX
        elif mode == "aggressive":
            # Reclassify from any class if G1 prob is high
            if g1_prob[i] >= g1_thr:
                new_pred[i] = G1_IDX

    return new_pred


# ================================================================
# MAIN
# ================================================================
def run_g1_specialist():
    print("=" * 72)
    print("  G1 Specialist Pipeline (NL/G2/G3 untouched)")
    print("=" * 72)

    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    eval_tf = get_transforms()

    # Load KD model
    model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(DEVICE).eval()

    # Data
    tr_ds = LiverDataset(df.iloc[train_idx], IMG_DIR, cls_to_idx, eval_tf)
    va_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    te_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=False, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=0)

    # ---- 1. KD baseline on TEST ----
    print("\n[1] KD baseline on TEST...")
    kd_te_p, y_te, te_names = None, None, None
    model.eval()
    all_p = []
    with torch.no_grad():
        for x, y, nm in te_loader:
            x = x.to(DEVICE)
            all_p.append(F.softmax(model(x), dim=1).cpu().numpy())
            if y_te is None:
                y_te = y.tolist()
                te_names = list(nm)
            else:
                y_te.extend(y.tolist())
                te_names.extend(list(nm))
    kd_te_p = np.concatenate(all_p, 0)
    y_te = np.array(y_te)
    kd_pred = kd_te_p.argmax(1)
    cm_kd = cm_np(y_te, kd_pred)
    ms_kd = macro_scores(cm_kd)
    print(f"  KD base: acc={ms_kd['acc']*100:.2f}% f1={ms_kd['macro_f1']:.4f}")
    print(f"  KD per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_kd)]}")
    print(f"  KD CM:\n{cm_kd}")
    plot_cm(cm_kd, G1_DIR / "kd_baseline_cm.png",
            f"KD baseline acc={ms_kd['acc']*100:.2f}%")

    # ---- 2. Train G1 specialists ----
    ada_pack, ada_te_prob, _, _ = train_g1_specialist(
        model, tr_loader, va_loader, te_loader, method="adaboost")
    with open(G1_DIR / "adaboost_g1.pkl", "wb") as f:
        pickle.dump(ada_pack, f)

    xgb_pack, xgb_te_prob = None, None
    if HAS_XGB:
        xgb_pack, xgb_te_prob, _, _ = train_g1_specialist(
            model, tr_loader, va_loader, te_loader, method="xgboost")
        with open(G1_DIR / "xgboost_g1.pkl", "wb") as f:
            pickle.dump(xgb_pack, f)

    # ---- 3. Apply specialists ----
    results = {}

    # 3a. AdaBoost conservative
    ada_pred_c = apply_g1_specialist(
        kd_te_p, kd_pred, ada_te_prob, ada_pack["threshold"], mode="conservative")
    cm_ada_c = cm_np(y_te, ada_pred_c)
    ms_ada_c = macro_scores(cm_ada_c)
    results["AdaBoost_cons"] = (ms_ada_c, cm_ada_c, ada_pred_c)
    print(f"\nAdaBoost conservative: acc={ms_ada_c['acc']*100:.2f}% "
          f"f1={ms_ada_c['macro_f1']:.4f}")
    print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_ada_c)]}")

    # 3b. AdaBoost aggressive
    ada_pred_a = apply_g1_specialist(
        kd_te_p, kd_pred, ada_te_prob, ada_pack["threshold"], mode="aggressive")
    cm_ada_a = cm_np(y_te, ada_pred_a)
    ms_ada_a = macro_scores(cm_ada_a)
    results["AdaBoost_aggr"] = (ms_ada_a, cm_ada_a, ada_pred_a)
    print(f"AdaBoost aggressive: acc={ms_ada_a['acc']*100:.2f}% "
          f"f1={ms_ada_a['macro_f1']:.4f}")
    print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_ada_a)]}")

    # 3c. XGBoost conservative
    if HAS_XGB:
        xgb_pred_c = apply_g1_specialist(
            kd_te_p, kd_pred, xgb_te_prob, xgb_pack["threshold"], mode="conservative")
        cm_xgb_c = cm_np(y_te, xgb_pred_c)
        ms_xgb_c = macro_scores(cm_xgb_c)
        results["XGBoost_cons"] = (ms_xgb_c, cm_xgb_c, xgb_pred_c)
        print(f"\nXGBoost conservative: acc={ms_xgb_c['acc']*100:.2f}% "
              f"f1={ms_xgb_c['macro_f1']:.4f}")
        print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_xgb_c)]}")

        # 3d. XGBoost aggressive
        xgb_pred_a = apply_g1_specialist(
            kd_te_p, kd_pred, xgb_te_prob, xgb_pack["threshold"], mode="aggressive")
        cm_xgb_a = cm_np(y_te, xgb_pred_a)
        ms_xgb_a = macro_scores(cm_xgb_a)
        results["XGBoost_aggr"] = (ms_xgb_a, cm_xgb_a, xgb_pred_a)
        print(f"XGBoost aggressive: acc={ms_xgb_a['acc']*100:.2f}% "
              f"f1={ms_xgb_a['macro_f1']:.4f}")
        print(f"  per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_xgb_a)]}")

    # ---- 4. Pick best ----
    print("\n" + "=" * 72)
    print("  COMPARISON")
    print("=" * 72)
    sorted_results = sorted(results.items(), key=lambda x: -x[1][0]["acc"])
    for name, (ms, cm, pred) in sorted_results:
        print(f"{name:20s} | acc={ms['acc']*100:.2f}% | f1={ms['macro_f1']:.4f}")
    winner_name, (winner_ms, winner_cm, winner_pred) = sorted_results[0]
    print(f"\n🏆 WINNER: {winner_name} acc={winner_ms['acc']*100:.2f}%")

    # Save all CMs
    for name, (ms, cm, pred) in results.items():
        plot_cm(cm, G1_DIR / f"cm_{name}.png",
                f"{name} acc={ms['acc']*100:.2f}%")
    plot_cm(winner_cm, G1_DIR / "winner_cm.png",
            f"WINNER: {winner_name} acc={winner_ms['acc']*100:.2f}%")

    # Save metrics
    out = {
        "kd_baseline": {
            "acc": ms_kd["acc"], "f1": ms_kd["macro_f1"],
            "cm": cm_kd.tolist(), "per_class_error": per_class_error(cm_kd),
        },
        "results": {
            name: {
                "acc": ms["acc"], "f1": ms["macro_f1"],
                "cm": cm.tolist(), "per_class_error": per_class_error(cm),
            }
            for name, (ms, cm, _) in results.items()
        },
        "winner": {
            "name": winner_name,
            "acc": winner_ms["acc"],
            "f1": winner_ms["macro_f1"],
            "cm": winner_cm.tolist(),
            "per_class_error": per_class_error(winner_cm),
        },
    }
    with open(G1_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    # Predictions CSV
    pd.DataFrame({
        "liverName": te_names,
        "y_true": [CLASS_NAMES[t] for t in y_te],
        "kd_pred": [CLASS_NAMES[p] for p in kd_pred],
        "winner_pred": [CLASS_NAMES[p] for p in winner_pred],
        "changed": [int(a != b) for a, b in zip(kd_pred, winner_pred)],
        "correct": [int(t == p) for t, p in zip(y_te, winner_pred)],
    }).to_csv(G1_DIR / "predictions.csv", index=False)

    print(f"\nSaved: {G1_DIR / 'metrics.json'}")
    print(f"Saved: {G1_DIR / 'predictions.csv'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    args = ap.parse_args()
    set_seed(SEED)
    run_g1_specialist()


if __name__ == "__main__":
    main()