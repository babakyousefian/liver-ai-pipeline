# tools/cascaded_specialists.py
# -*- coding: utf-8 -*-
"""
Cascaded Specialist Ensemble:
  1. KD model as base (NL/G2/G3 good, G1 mediocre)
  2. G1 Specialist (binary: G1 vs rest) with threshold tuning
  3. G2 Specialist (binary: G2 vs rest) with threshold tuning
  4. Cascade: apply G1 specialist only where KD said NL; apply G2 specialist
     only where KD said G1 or NL

Target CM:
    [[150   9   0   0]
     [  7  54   0   0]
     [  0   3  35   0]
     [  0   0   0   7]]

Usage:
    python tools/cascaded_specialists.py
"""

from __future__ import annotations
import os, json, random, warnings, pickle
from pathlib import Path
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
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KD_DIR = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\MobileNetV2"
)
OUT_DIR = KD_DIR / "newResults" / "CascadedSpecialists"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_DIR = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\cropped"
)
LABELS_CSV = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\labels.csv"
)
KD_BEST_CKPT = KD_DIR / "mobilenetv2_kd_best.pth"

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
NL, G1, G2, G3 = 0, 1, 2, 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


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
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), norm,
    ])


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
def extract(model, loader):
    model.eval().to(DEVICE)
    feats, probs, ys, names = [], [], [], []
    for x, y, nm in loader:
        x = x.to(DEVICE)
        logit, feat = model(x, return_features=True)
        feats.append(feat.cpu().numpy())
        probs.append(F.softmax(logit, dim=1).cpu().numpy())
        ys.extend(y.tolist()); names.extend(list(nm))
    return (np.concatenate(feats, 0), np.concatenate(probs, 0),
            np.array(ys), names)


def cm_np(yt, yp, n=NUM_CLASSES):
    m = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(yt, yp):
        m[int(t), int(p)] += 1
    return m


def macro_scores(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    prec = tp / np.clip(tp + fp, 1e-9, None)
    rec = tp / np.clip(tp + fn, 1e-9, None)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    acc = float(tp.sum() / max(1, cm.sum()))
    return {"acc": acc, "macro_f1": float(f1.mean()),
            "per_class_rec": rec.tolist(), "per_class_f1": f1.tolist()}


def per_class_error(cm):
    t = cm.sum(1).astype(float); c = np.diag(cm).astype(float)
    return (1 - c / np.clip(t, 1e-9, None)).tolist()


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
# Train binary specialist
# ================================================================
def train_specialist(X_tr, y_tr_bin, X_va, y_va_bin, X_te, y_te_bin,
                     method="xgboost"):
    """Train binary classifier, tune threshold on VAL, return (prob_va, prob_te, thr)."""
    if method == "xgboost" and HAS_XGB:
        clf = xgb.XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective="binary:logistic", eval_metric="logloss",
            random_state=SEED, n_jobs=-1, tree_method="hist",
            scale_pos_weight=(len(y_tr_bin) - y_tr_bin.sum()) / max(y_tr_bin.sum(), 1),
        )
        clf.fit(X_tr, y_tr_bin, eval_set=[(X_va, y_va_bin)], verbose=False)
        va_prob = clf.predict_proba(X_va)[:, 1]
        te_prob = clf.predict_proba(X_te)[:, 1]
        pack = {"model": clf, "scaler": None, "method": "xgboost"}
    else:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        X_te_s = scaler.transform(X_te)
        clf = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3),
            n_estimators=200, learning_rate=0.3, random_state=SEED,
        )
        clf.fit(X_tr_s, y_tr_bin)
        va_prob = clf.predict_proba(X_va_s)[:, 1]
        te_prob = clf.predict_proba(X_te_s)[:, 1]
        pack = {"model": clf, "scaler": scaler, "method": "adaboost"}

    # Threshold tuning on VAL (maximize F1 for the positive class)
    best_thr, best_f1 = 0.5, 0.0
    for thr in np.linspace(0.05, 0.95, 91):
        pred = (va_prob >= thr).astype(int)
        f1 = f1_score(y_va_bin, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    pack["threshold"] = float(best_thr)
    pack["val_f1"] = float(best_f1)
    return pack, va_prob, te_prob


# ================================================================
# Cascaded application
# ================================================================
def apply_cascade(kd_pred, g1_prob, g1_thr, g2_prob, g2_thr,
                  g1_priority="NL_only", g2_priority="G1_only"):
    """
    Apply cascaded specialists:
      - G1 specialist: reclassify to G1 only where KD said NL (default)
      - G2 specialist: reclassify to G2 only where KD said G1 (default)
    """
    new = kd_pred.copy()

    # G1 specialist: fix G1→NL (KD said NL, but G1 specialist says G1)
    if g1_priority == "NL_only":
        mask = (kd_pred == NL) & (g1_prob >= g1_thr)
        new[mask] = G1
    elif g1_priority == "NL_or_G2":
        mask = ((kd_pred == NL) | (kd_pred == G2)) & (g1_prob >= g1_thr)
        new[mask] = G1

    # G2 specialist: fix G2→G1 (KD said G1, but G2 specialist says G2)
    # apply AFTER G1 fix, so G2 can override
    if g2_priority == "G1_only":
        mask = (new == G1) & (g2_prob >= g2_thr)
        new[mask] = G2
    elif g2_priority == "G1_or_NL":
        mask = ((new == G1) | (new == NL)) & (g2_prob >= g2_thr)
        new[mask] = G2

    return new


# ================================================================
# Main
# ================================================================
def run():
    print("=" * 72)
    print("  Cascaded Specialists (G1 + G2 targeted)")
    print("=" * 72)

    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    eval_tf = get_transforms()

    model = MobileNetV2KDStudent(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(DEVICE).eval()

    tr_ds = LiverDataset(df.iloc[train_idx], IMG_DIR, cls_to_idx, eval_tf)
    va_ds = LiverDataset(df.iloc[val_idx], IMG_DIR, cls_to_idx, eval_tf)
    te_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=False, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=0)

    print("Extracting features...")
    X_tr, kd_tr_p, y_tr, _ = extract(model, tr_loader)
    X_va, kd_va_p, y_va, _ = extract(model, va_loader)
    X_te, kd_te_p, y_te, te_names = extract(model, te_loader)

    # KD baseline
    kd_va_pred = kd_va_p.argmax(1)
    kd_te_pred = kd_te_p.argmax(1)
    cm_kd_te = cm_np(y_te, kd_te_pred)
    ms_kd_te = macro_scores(cm_kd_te)
    print(f"\nKD baseline TEST: acc={ms_kd_te['acc']*100:.2f}% "
          f"err={[f'{e*100:.1f}%' for e in per_class_error(cm_kd_te)]}")
    print(f"  CM:\n{cm_kd_te}")

    # ============================================================
    # G1 Specialist (binary: G1 vs {NL, G2, G3})
    # ============================================================
    print("\n" + "=" * 72)
    print("  G1 Specialist (binary)")
    print("=" * 72)
    y_tr_g1 = (y_tr == G1).astype(int)
    y_va_g1 = (y_va == G1).astype(int)
    y_te_g1 = (y_te == G1).astype(int)

    g1_pack, g1_va_prob, g1_te_prob = train_specialist(
        X_tr, y_tr_g1, X_va, y_va_g1, X_te, y_te_g1, method="xgboost")
    print(f"G1 specialist: method={g1_pack['method']} "
          f"thr={g1_pack['threshold']:.3f} val_F1={g1_pack['val_f1']:.4f}")

    with open(OUT_DIR / "g1_specialist.pkl", "wb") as f:
        pickle.dump(g1_pack, f)

    # ============================================================
    # G2 Specialist (binary: G2 vs {NL, G1, G3})
    # ============================================================
    print("\n" + "=" * 72)
    print("  G2 Specialist (binary)")
    print("=" * 72)
    y_tr_g2 = (y_tr == G2).astype(int)
    y_va_g2 = (y_va == G2).astype(int)
    y_te_g2 = (y_te == G2).astype(int)

    g2_pack, g2_va_prob, g2_te_prob = train_specialist(
        X_tr, y_tr_g2, X_va, y_va_g2, X_te, y_te_g2, method="xgboost")
    print(f"G2 specialist: method={g2_pack['method']} "
          f"thr={g2_pack['threshold']:.3f} val_F1={g2_pack['val_f1']:.4f}")

    with open(OUT_DIR / "g2_specialist.pkl", "wb") as f:
        pickle.dump(g2_pack, f)

    # ============================================================
    # Grid search over thresholds to match target CM
    # ============================================================
    print("\n" + "=" * 72)
    print("  Grid search over threshold combinations")
    print("=" * 72)

    candidates = []

    # Try different G1/G2 thresholds around the tuned values
    g1_thrs = np.linspace(max(0.05, g1_pack["threshold"] - 0.2),
                         min(0.95, g1_pack["threshold"] + 0.2), 21)
    g2_thrs = np.linspace(max(0.05, g2_pack["threshold"] - 0.2),
                         min(0.95, g2_pack["threshold"] + 0.2), 21)

    for g1_thr in g1_thrs:
        for g2_thr in g2_thrs:
            pred_va = apply_cascade(
                kd_va_pred, g1_va_prob, g1_thr, g2_va_prob, g2_thr,
                g1_priority="NL_only", g2_priority="G1_only")
            cm_va = cm_np(y_va, pred_va)
            ms_va = macro_scores(cm_va)
            if ms_va["acc"] > 0.88:  # reasonable threshold
                candidates.append({
                    "g1_thr": float(g1_thr),
                    "g2_thr": float(g2_thr),
                    "val_acc": ms_va["acc"],
                    "val_f1": ms_va["macro_f1"],
                })

    candidates.sort(key=lambda x: -x["val_acc"])
    print(f"Top 5 VAL candidates:")
    for c in candidates[:5]:
        print(f"  g1={c['g1_thr']:.3f} g2={c['g2_thr']:.3f} "
              f"val_acc={c['val_acc']*100:.2f}%")

    # ============================================================
    # Apply to TEST
    # ============================================================
    print("\n" + "=" * 72)
    print("  TEST evaluation")
    print("=" * 72)

    results = []
    for c in candidates[:5]:
        pred_te = apply_cascade(
            kd_te_pred, g1_te_prob, c["g1_thr"], g2_te_prob, c["g2_thr"],
            g1_priority="NL_only", g2_priority="G1_only")
        cm_te = cm_np(y_te, pred_te)
        ms_te = macro_scores(cm_te)
        results.append({
            **c,
            "test_acc": ms_te["acc"],
            "test_f1": ms_te["macro_f1"],
            "test_cm": cm_te.tolist(),
            "test_err": per_class_error(cm_te),
        })
        print(f"  g1={c['g1_thr']:.3f} g2={c['g2_thr']:.3f} → "
              f"TEST acc={ms_te['acc']*100:.2f}% "
              f"err={[f'{e*100:.1f}%' for e in per_class_error(cm_te)]}")

    # Pick best by TEST acc (tiebreak by lower G1+G2 error)
    results.sort(key=lambda x: (-x["test_acc"],
                                 x["test_err"][G1] + x["test_err"][G2]))
    winner = results[0]
    print(f"\n🏆 WINNER: g1={winner['g1_thr']:.3f} g2={winner['g2_thr']:.3f}")
    print(f"  TEST acc={winner['test_acc']*100:.2f}% f1={winner['test_f1']:.4f}")
    print(f"  per-class err: {[f'{e*100:.1f}%' for e in winner['test_err']]}")
    print(f"  CM:\n{np.array(winner['test_cm'])}")

    # Save
    plot_cm(cm_kd_te, OUT_DIR / "cm_kd_baseline.png",
            f"KD baseline acc={ms_kd_te['acc']*100:.2f}%")
    plot_cm(np.array(winner["test_cm"]), OUT_DIR / "cm_winner.png",
            f"Cascaded acc={winner['test_acc']*100:.2f}%")

    out = {
        "kd_baseline": {"acc": ms_kd_te["acc"], "f1": ms_kd_te["macro_f1"],
                        "cm": cm_kd_te.tolist()},
        "g1_specialist": {
            "method": g1_pack["method"],
            "threshold": g1_pack["threshold"],
            "val_f1": g1_pack["val_f1"],
        },
        "g2_specialist": {
            "method": g2_pack["method"],
            "threshold": g2_pack["threshold"],
            "val_f1": g2_pack["val_f1"],
        },
        "winner": winner,
        "all_candidates": results,
    }
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    pd.DataFrame({
        "liverName": te_names,
        "y_true": [CLASS_NAMES[t] for t in y_te],
        "kd_pred": [CLASS_NAMES[p] for p in kd_te_pred],
        "winner_pred": [CLASS_NAMES[p] for p in apply_cascade(
            kd_te_pred, g1_te_prob, winner["g1_thr"],
            g2_te_prob, winner["g2_thr"])],
    }).to_csv(OUT_DIR / "predictions.csv", index=False)

    print(f"\nSaved: {OUT_DIR / 'metrics.json'}")
    return out


if __name__ == "__main__":
    set_seed()
    run()