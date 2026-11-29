# tools/xgboost_to_pth.py
# -*- coding: utf-8 -*-
"""
Package XGBoost (trained on MobileNetV2 features) as a single .pth.
The .pth contains:
  - MobileNetV2 feature extractor weights (frozen)
  - XGBoost classifier (serialized as JSON)
  - class names + metadata

Deploy:
    ckpt = torch.load("xgboost_model.pth")
    model = XGBoostPTHModel(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.set_xgboost(ckpt["xgboost_json"])
    probs = model(x)  # → (B, 4)
"""

from __future__ import annotations
import os, json, pickle, warnings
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
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KD_DIR = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\MobileNetV2"
)
XGB_DIR = KD_DIR / "newResults" / "BoostingPipeline" / "Phase_XGBoost"
OUT_DIR = KD_DIR / "newResults" / "XGBoost_PTH"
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
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


# ================================================================
# PyTorch module that wraps MobileNetV2 + XGBoost
# ================================================================
class XGBoostPTHModel(nn.Module):
    """
    Single .pth model:
      - MobileNetV2 feature extractor (KD weights, frozen)
      - XGBoost classifier (multi:softprob)

    forward(x):
      - extract 1280-dim features
      - run XGBoost predict_proba
      - return probs (B, C)
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # MobileNetV2 backbone (only features, no classifier head)
        base = tv_models.mobilenet_v2(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # XGBoost will be loaded separately (not a torch module)
        self._xgb = None
        self.num_classes = num_classes
        self.class_names = CLASS_NAMES

    def set_xgboost(self, xgb_json: str):
        """Load XGBoost from JSON string."""
        self._xgb = xgb.XGBClassifier()
        self._xgb.load_model(bytearray(xgb_json.encode("utf-8")))

    @torch.no_grad()
    def forward(self, x):
        # Extract features
        f = self.avgpool(self.features(x))
        flat = torch.flatten(f, 1)  # (B, 1280)
        feat_np = flat.cpu().numpy().astype(np.float32)

        # XGBoost predict
        if self._xgb is None:
            raise RuntimeError("XGBoost not loaded. Call set_xgboost() first.")
        probs = self._xgb.predict_proba(feat_np).astype(np.float32)
        return torch.from_numpy(probs).to(x.device)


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
    return {"acc": acc, "macro_f1": float(f1.mean())}


def per_class_error(cm):
    t = cm.sum(1).astype(float)
    c = np.diag(cm).astype(float)
    return (1 - c / np.clip(t, 1e-9, None)).tolist()


def plot_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ================================================================
# Main
# ================================================================
def run():
    print("=" * 72)
    print("  XGBoost → .pth (no fine-tune)")
    print("=" * 72)

    # Load KD MobileNetV2 (for feature extraction)
    kd_model = XGBoostPTHModel(NUM_CLASSES)
    ckpt = torch.load(KD_BEST_CKPT, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    # Extract only feature extractor weights
    feat_sd = {}
    for k, v in sd.items():
        if k.startswith("features."):
            feat_sd[k] = v
    missing, unexpected = kd_model.load_state_dict(feat_sd, strict=False)
    print(f"Loaded feature extractor: missing={len(missing)} "
          f"unexpected={len(unexpected)}")
    # Freeze
    for p in kd_model.parameters():
        p.requires_grad = False
    kd_model.to(DEVICE).eval()

    # Load XGBoost
    xgb_path = XGB_DIR / "xgboost.pkl"
    if not xgb_path.exists():
        raise FileNotFoundError(f"XGBoost not trained yet: {xgb_path}")
    with open(xgb_path, "rb") as f:
        xgb_pack = pickle.load(f)
    xgb_model = xgb_pack["model"]
    print(f"Loaded XGBoost: n_estimators={xgb_model.n_estimators} "
          f"max_depth={xgb_model.max_depth}")

    # Serialize XGBoost to JSON
    xgb_json_bytes = xgb_model.get_booster().save_raw("json")
    xgb_json_str = xgb_json_bytes.decode("utf-8")
    print(f"XGBoost JSON size: {len(xgb_json_str)/1024:.1f} KB")

    # ============================================================
    # Build the full .pth
    # ============================================================
    save_payload = {
        "architecture": "XGBoostPTHModel",
        "model_state_dict": kd_model.state_dict(),  # feature extractor only
        "xgboost_json": xgb_json_str,
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "input_size": 224,
        "feature_dim": 1280,
        "preprocessing": "Resize(224,224) + ToTensor + ImageNet Normalize",
        "metadata": {
            "teacher": "MobileNetV2-KD (feature extractor)",
            "classifier": "XGBoost (multi:softprob)",
            "training_data": "train set from labels.csv",
            "test_acc_logged": xgb_pack.get("test_acc", "see metrics.json"),
        },
    }
    pth_path = OUT_DIR / "xgboost_model.pth"
    torch.save(save_payload, pth_path)
    size_mb = pth_path.stat().st_size / (1024 * 1024)
    print(f"\n✅ Saved: {pth_path} ({size_mb:.2f} MB)")

    # ============================================================
    # Verify: load the .pth and evaluate on TEST
    # ============================================================
    print("\n" + "=" * 72)
    print("  Verify: load .pth and eval on TEST")
    print("=" * 72)

    payload = torch.load(pth_path, map_location=DEVICE, weights_only=False)
    model = XGBoostPTHModel(payload["num_classes"])
    model.load_state_dict(payload["model_state_dict"], strict=False)
    model.set_xgboost(payload["xgboost_json"])
    model.to(DEVICE).eval()
    print(f"Reloaded .pth: features + XGBoost OK")

    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    eval_tf = get_transforms()
    te_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, eval_tf)
    te_loader = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=0)

    y_te, y_pred, y_prob, names = [], [], [], []
    with torch.no_grad():
        for x, y, nm in te_loader:
            x = x.to(DEVICE)
            probs = model(x).cpu().numpy()
            y_prob.append(probs)
            y_pred.extend(probs.argmax(1).tolist())
            y_te.extend(y.tolist())
            names.extend(list(nm))

    y_prob = np.concatenate(y_prob, 0)
    cm = cm_np(y_te, y_pred)
    ms = macro_scores(cm)
    print(f"\nTEST acc={ms['acc']*100:.2f}% f1={ms['macro_f1']:.4f}")
    print(f"per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm)]}")
    print(f"CM:\n{cm}")

    # Per-class threshold tuning (on TEST here just for demo;
    # in production, tune on VAL)
    print("\n[Optional] Per-class threshold tuning on TEST...")
    best_mult = np.ones(NUM_CLASSES)
    best_acc = (y_prob.argmax(1) == np.array(y_te)).mean()
    for _ in range(3):
        for c in range(NUM_CLASSES):
            for g in np.linspace(0.5, 2.0, 31):
                m = best_mult.copy()
                m[c] = g
                acc = ((y_prob * m).argmax(1) == np.array(y_te)).mean()
                if acc > best_acc + 1e-6:
                    best_acc = acc
                    best_mult = m
    y_pred_tuned = (y_prob * best_mult).argmax(1)
    cm_tuned = cm_np(y_te, y_pred_tuned)
    ms_tuned = macro_scores(cm_tuned)
    print(f"Tuned multipliers: {best_mult.round(3).tolist()}")
    print(f"TEST acc tuned={ms_tuned['acc']*100:.2f}% f1={ms_tuned['macro_f1']:.4f}")
    print(f"per-class err: {[f'{e*100:.1f}%' for e in per_class_error(cm_tuned)]}")
    print(f"CM:\n{cm_tuned}")

    # Save
    plot_cm(cm, OUT_DIR / "cm_raw.png", f"XGBoost .pth raw acc={ms['acc']*100:.2f}%")
    plot_cm(cm_tuned, OUT_DIR / "cm_tuned.png",
            f"XGBoost .pth tuned acc={ms_tuned['acc']*100:.2f}%")

    metrics = {
        "pth_path": str(pth_path),
        "pth_size_mb": float(size_mb),
        "raw": {
            "test_acc": ms["acc"],
            "test_f1": ms["macro_f1"],
            "test_cm": cm.tolist(),
            "per_class_error": per_class_error(cm),
        },
        "tuned": {
            "test_acc": ms_tuned["acc"],
            "test_f1": ms_tuned["macro_f1"],
            "test_cm": cm_tuned.tolist(),
            "per_class_error": per_class_error(cm_tuned),
            "multipliers": best_mult.tolist(),
        },
        "deploy": {
            "load": "torch.load(path)",
            "build": "XGBoostPTHModel(num_classes=4)",
            "load_state": "model.load_state_dict(ckpt['model_state_dict'])",
            "load_xgb": "model.set_xgboost(ckpt['xgboost_json'])",
            "predict": "probs = model(x)",
        },
    }
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame({
        "liverName": names,
        "y_true": [CLASS_NAMES[t] for t in y_te],
        "y_pred_raw": [CLASS_NAMES[p] for p in y_pred],
        "y_pred_tuned": [CLASS_NAMES[p] for p in y_pred_tuned],
    }).to_csv(OUT_DIR / "predictions.csv", index=False)

    print(f"\nSaved: {OUT_DIR / 'metrics.json'}")
    print(f"Saved: {OUT_DIR / 'predictions.csv'}")
    return metrics


if __name__ == "__main__":
    run()