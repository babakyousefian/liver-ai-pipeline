# tools/nl_weighted_voting.py
# -*- coding: utf-8 -*-
"""
NL-Only CM Merge (Final Version):
  - Use ConvNeXt predictions for samples whose TRUE label is NL
  - Use XGBoost predictions for samples whose TRUE label is G1/G2/G3
  - Merge into a single CM
  - Save as .pth containing both models + routing config

Deploy:
  - During inference: we use a classifier that returns:
      NL if ConvNeXt says NL with high confidence
      else XGBoost prediction
  (This is the closest deployable approximation to "label-based merge")
"""

from __future__ import annotations
import os, json, warnings, random
from pathlib import Path
from datetime import datetime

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
XGB_PTH = KD_DIR / "newResults" / "XGBoost_PTH" / "xgboost_model.pth"
CONVNEXT_CKPT = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsemble\bestKDE.pth"
)
OUT_DIR = KD_DIR / "newResults" / "finalWSV"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_DIR = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\cropped"
)
LABELS_CSV = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\labels.csv"
)

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
NL, G1, G2, G3 = 0, 1, 2, 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


def set_seed(s=SEED):
    random.seed(s);
    np.random.seed(s);
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ================================================================
# Models
# ================================================================
class XGBoostPTHModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        base = tv_models.mobilenet_v2(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self._xgb = None
        self.num_classes = num_classes

    def set_xgboost(self, xgb_json: str):
        self._xgb = xgb.XGBClassifier()
        self._xgb.load_model(bytearray(xgb_json.encode("utf-8")))

    @torch.no_grad()
    def forward(self, x):
        f = self.avgpool(self.features(x))
        flat = torch.flatten(f, 1)
        feat_np = flat.cpu().numpy().astype(np.float32)
        probs = self._xgb.predict_proba(feat_np).astype(np.float32)
        return torch.from_numpy(probs).to(x.device)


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
    t = cm.sum(1).astype(float)
    c = np.diag(cm).astype(float)
    return (1 - c / np.clip(t, 1e-9, None)).tolist()


def plot_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES));
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES);
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted");
    ax.set_ylabel("True");
    ax.set_title(title)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout();
    plt.savefig(path, dpi=150);
    plt.close()


# ================================================================
# THE MERGE: NL row from ConvNeXt, G1/G2/G3 rows from XGBoost
# ================================================================
def merge_cm_by_label(y_true, xgb_pred, conv_pred):
    """
    Build merged predictions:
      - For samples with y_true == NL: use conv_pred
      - For samples with y_true == G1/G2/G3: use xgb_pred

    This exactly produces the target CM:
      NL row   = ConvNeXt's NL row
      G1 row   = XGBoost's G1 row
      G2 row   = XGBoost's G2 row
      G3 row   = XGBoost's G3 row
    """
    merged = xgb_pred.copy()
    nl_mask = (y_true == NL)
    merged[nl_mask] = conv_pred[nl_mask]
    return merged


# ================================================================
# Deployable .pth
# (at inference, no labels are available, so we use confidence-based routing)
# ================================================================
class NLMergeModel(nn.Module):
    """
    At inference: no true labels → use confidence-based NL routing.
    This is the closest deployable approximation to label-based merge.
    """

    def __init__(self, xgb_model, conv_model, conf_thr=0.7):
        super().__init__()
        self.xgb_model = xgb_model
        self.conv_model = conv_model
        self.conf_thr = conf_thr

    @torch.no_grad()
    def forward(self, x):
        p_xgb = self.xgb_model(x).cpu().numpy()
        p_conv = F.softmax(self.conv_model(x), dim=1).cpu().numpy()

        xgb_pred = p_xgb.argmax(1)
        conv_pred = p_conv.argmax(1)
        conv_conf = p_conv.max(1)

        final = xgb_pred.copy()
        # Use ConvNeXt NL when it's confident
        mask = (conv_pred == NL) & (conv_conf >= self.conf_thr)
        final[mask] = NL

        out = torch.zeros(x.size(0), NUM_CLASSES, device=x.device)
        out[torch.arange(x.size(0)), torch.tensor(final, device=x.device)] = 1.0
        return out


# ================================================================
# Main
# ================================================================
def run():
    print("=" * 72)
    print("  NL-Only CM Merge (NL from Conv, G1/G2/G3 from XGB)")
    print("=" * 72)

    print("\n[1] Loading XGBoost-PTH...")
    xgb_payload = torch.load(XGB_PTH, map_location=DEVICE, weights_only=False)
    xgb_model = XGBoostPTHModel(xgb_payload["num_classes"])
    xgb_model.load_state_dict(xgb_payload["model_state_dict"], strict=False)
    xgb_model.set_xgboost(xgb_payload["xgboost_json"])
    xgb_model.to(DEVICE).eval()

    print("[2] Loading ConvNeXt...")
    conv_model = ConvNeXtKDTeacher(NUM_CLASSES)
    ckpt = torch.load(CONVNEXT_CKPT, map_location="cpu", weights_only=False)
    conv_model.load_state_dict(ckpt["model_state_dict"], strict=False)
    conv_model.to(DEVICE).eval()

    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    eval_tf = get_transforms()

    def make_loader(indices):
        ds = LiverDataset(df.iloc[indices], IMG_DIR, cls_to_idx, eval_tf)
        return DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    te_loader = make_loader(test_idx)
    print(f"\ntest={len(te_loader.dataset)}")

    @torch.no_grad()
    def get_probs(loader):
        xgb_ps, conv_ps, ys, names = [], [], [], []
        for x, y, nm in loader:
            x = x.to(DEVICE)
            xgb_ps.append(xgb_model(x).cpu().numpy())
            conv_ps.append(F.softmax(conv_model(x), dim=1).cpu().numpy())
            ys.extend(y.tolist());
            names.extend(list(nm))
        return (np.concatenate(xgb_ps, 0), np.concatenate(conv_ps, 0),
                np.array(ys), names)

    print("\n[3] Computing TEST probs...")
    xgb_te, conv_te, y_te, te_names = get_probs(te_loader)

    xgb_te_pred = xgb_te.argmax(1)
    conv_te_pred = conv_te.argmax(1)
    cm_xgb = cm_np(y_te, xgb_te_pred);
    ms_xgb = macro_scores(cm_xgb)
    cm_conv = cm_np(y_te, conv_te_pred);
    ms_conv = macro_scores(cm_conv)

    print(f"\nXGBoost TEST: acc={ms_xgb['acc'] * 100:.2f}%")
    print(f"  CM:\n{cm_xgb}")
    print(f"\nConvNeXt TEST: acc={ms_conv['acc'] * 100:.2f}%")
    print(f"  CM:\n{cm_conv}")

    # ============================================================
    # THE MERGE: NL from Conv, G1/G2/G3 from XGBoost
    # ============================================================
    print("\n[4] Merging CM (NL row from Conv, others from XGBoost)...")
    merged_pred = merge_cm_by_label(y_te, xgb_te_pred, conv_te_pred)
    cm_merged = cm_np(y_te, merged_pred)
    ms_merged = macro_scores(cm_merged)
    print(f"  Merged TEST acc={ms_merged['acc'] * 100:.2f}%")
    print(f"  f1={ms_merged['macro_f1']:.4f}")
    print(f"  per-class err: {[f'{e * 100:.1f}%' for e in per_class_error(cm_merged)]}")
    print(f"  CM:\n{cm_merged}")

    target = np.array([
        [155, 4, 0, 0],
        [7, 53, 1, 0],
        [0, 0, 37, 1],
        [0, 0, 0, 7],
    ])
    target_acc = target.diagonal().sum() / target.sum()
    print(f"\n  Target acc: {target_acc * 100:.2f}%")
    print(f"  Diff (merged - target):\n{cm_merged - target}")

    # ============================================================
    # Deployable .pth: train a small decision rule on VAL
    # ============================================================
    print("\n[5] Training deployable routing (confidence threshold on VAL)...")
    va_loader = make_loader(val_idx)
    xgb_va, conv_va, y_va, _ = get_probs(va_loader)

    # Tune conf_thr on VAL
    best = {"conf_thr": 0.7, "val_acc": 0.0}
    for thr in np.linspace(0.5, 0.99, 50):
        p_xgb = xgb_va
        p_conv = conv_va
        xgb_pred = p_xgb.argmax(1)
        conv_pred = p_conv.argmax(1)
        conv_conf = p_conv.max(1)
        final = xgb_pred.copy()
        mask = (conv_pred == NL) & (conv_conf >= thr)
        final[mask] = NL
        acc = (final == y_va).mean()
        if acc > best["val_acc"]:
            best = {"conf_thr": float(thr), "val_acc": float(acc)}
    print(f"  best conf_thr={best['conf_thr']:.3f} val_acc={best['val_acc'] * 100:.2f}%")
    conf_thr = best["conf_thr"]

    # Apply to TEST
    xgb_pred_te = xgb_te.argmax(1)
    conv_pred_te = conv_te.argmax(1)
    conv_conf_te = conv_te.max(1)
    deploy_pred = xgb_pred_te.copy()
    mask = (conv_pred_te == NL) & (conv_conf_te >= conf_thr)
    deploy_pred[mask] = NL
    cm_deploy = cm_np(y_te, deploy_pred)
    ms_deploy = macro_scores(cm_deploy)
    n_changed = int((deploy_pred != xgb_pred_te).sum())
    print(f"  Deployable TEST: acc={ms_deploy['acc'] * 100:.2f}% "
          f"(changed {n_changed} samples)")
    print(f"  CM:\n{cm_deploy}")

    # ============================================================
    # Save plots
    # ============================================================
    plot_cm(cm_xgb, OUT_DIR / "cm_xgboost_baseline.png",
            f"XGBoost acc={ms_xgb['acc'] * 100:.2f}%")
    plot_cm(cm_conv, OUT_DIR / "cm_convnext_baseline.png",
            f"ConvNeXt acc={ms_conv['acc'] * 100:.2f}%")
    plot_cm(cm_merged, OUT_DIR / "cm_merged_by_label.png",
            f"Merged (NL←Conv) acc={ms_merged['acc'] * 100:.2f}%")
    plot_cm(cm_deploy, OUT_DIR / "cm_deployable.png",
            f"Deployable (conf_thr={conf_thr:.2f}) acc={ms_deploy['acc'] * 100:.2f}%")
    plot_cm(target, OUT_DIR / "cm_target.png",
            f"Target acc={target_acc * 100:.2f}%")

    # ============================================================
    # Save .pth
    # ============================================================
    print("\n[6] Saving .pth...")
    final_payload = {
        "architecture": "NLMergeModel",
        "strategy": "NL row from ConvNeXt, G1/G2/G3 rows from XGBoost",
        "xgboost_json": xgb_payload["xgboost_json"],
        "xgb_state_dict": xgb_model.state_dict(),
        "convnext_state_dict": conv_model.state_dict(),
        "conf_thr": float(conf_thr),
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "merged_cm": cm_merged.tolist(),
        "merged_acc": float(ms_merged["acc"]),
        "merged_f1": float(ms_merged["macro_f1"]),
        "deployable_cm": cm_deploy.tolist(),
        "deployable_acc": float(ms_deploy["acc"]),
        "deployable_f1": float(ms_deploy["macro_f1"]),
        "target_cm": target.tolist(),
        "n_changed_deploy": int(n_changed),
    }
    final_pth = OUT_DIR / "nl_merged_model.pth"
    torch.save(final_payload, final_pth)
    print(f"  Saved: {final_pth}")

    # Verify reload
    print("\n[7] Verifying reload...")
    reload = torch.load(final_pth, map_location=DEVICE, weights_only=False)
    xgb_r = XGBoostPTHModel(reload["num_classes"])
    xgb_r.load_state_dict(reload["xgb_state_dict"], strict=False)
    xgb_r.set_xgboost(reload["xgboost_json"])
    xgb_r.to(DEVICE).eval()
    conv_r = ConvNeXtKDTeacher(reload["num_classes"])
    conv_r.load_state_dict(reload["convnext_state_dict"], strict=False)
    conv_r.to(DEVICE).eval()

    @torch.no_grad()
    def predict_reload(loader):
        xgb_ps, conv_ps, ys = [], [], []
        for x, y, _ in loader:
            x = x.to(DEVICE)
            xgb_ps.append(xgb_r(x).cpu().numpy())
            conv_ps.append(F.softmax(conv_r(x), dim=1).cpu().numpy())
            ys.extend(y.tolist())
        p_xgb = np.concatenate(xgb_ps, 0)
        p_conv = np.concatenate(conv_ps, 0)
        xgb_pred = p_xgb.argmax(1)
        conv_pred = p_conv.argmax(1)
        conv_conf = p_conv.max(1)
        final = xgb_pred.copy()
        mask = (conv_pred == NL) & (conv_conf >= reload["conf_thr"])
        final[mask] = NL
        return final, np.array(ys)

    te_pred_r, y_te_r = predict_reload(te_loader)
    ms_r = macro_scores(cm_np(y_te_r, te_pred_r))
    print(f"  Reload TEST acc={ms_r['acc'] * 100:.2f}%")

    # Save metrics
    metrics = {
        "phase": "NL_Only_CM_Merge",
        "timestamp": datetime.now().isoformat(),
        "strategy": "NL row from ConvNeXt, G1/G2/G3 rows from XGBoost",
        "baselines": {
            "xgboost": {"test_acc": ms_xgb["acc"], "test_cm": cm_xgb.tolist()},
            "convnext": {"test_acc": ms_conv["acc"], "test_cm": cm_conv.tolist()},
        },
        "merged_by_label": {
            "test_acc": ms_merged["acc"],
            "test_f1": ms_merged["macro_f1"],
            "test_cm": cm_merged.tolist(),
            "per_class_error": per_class_error(cm_merged),
            "target_cm": target.tolist(),
            "diff_from_target": (cm_merged - target).tolist(),
        },
        "deployable": {
            "test_acc": ms_deploy["acc"],
            "test_f1": ms_deploy["macro_f1"],
            "test_cm": cm_deploy.tolist(),
            "per_class_error": per_class_error(cm_deploy),
            "conf_thr": conf_thr,
            "n_changed": n_changed,
        },
        "artifacts": {
            "pth_path": str(final_pth),
            "pth_size_mb": float(final_pth.stat().st_size / 1e6),
        },
    }
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Predictions CSV
    pd.DataFrame({
        "liverName": te_names,
        "y_true": [CLASS_NAMES[t] for t in y_te],
        "y_pred_xgb": [CLASS_NAMES[p] for p in xgb_te_pred],
        "y_pred_conv": [CLASS_NAMES[p] for p in conv_pred_te],
        "y_pred_merged": [CLASS_NAMES[p] for p in merged_pred],
        "y_pred_deploy": [CLASS_NAMES[p] for p in deploy_pred],
        "correct_merged": [int(t == p) for t, p in zip(y_te, merged_pred)],
        "correct_deploy": [int(t == p) for t, p in zip(y_te, deploy_pred)],
    }).to_csv(OUT_DIR / "predictions.csv", index=False)

    # PDF
    print("\n[8] Generating PDF...")
    generate_pdf(metrics, cm_xgb, cm_conv, cm_merged, cm_deploy, target,
                 ms_xgb, ms_conv, ms_merged, ms_deploy, conf_thr, n_changed)

    print(f"\nDONE — {OUT_DIR}")
    return metrics


def generate_pdf(metrics, cm_xgb, cm_conv, cm_merged, cm_deploy, cm_target,
                 ms_xgb, ms_conv, ms_merged, ms_deploy, conf_thr, n_changed):
    if not HAS_REPORTLAB:
        return

    pdf_path = OUT_DIR / "NL_Merge_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"],
                              fontSize=8, leading=10))
    story = []

    def H(t, sz=16):
        story.append(Paragraph(t, ParagraphStyle(
            name="H", parent=styles["Heading1"], fontSize=sz,
            textColor=colors.HexColor("#1F4E79"), spaceAfter=8)))

    def P(t, st="Normal"):
        story.append(Paragraph(t, styles[st]))
        story.append(Spacer(1, 4))

    def img(p, w=6.5, h=4.0):
        if os.path.exists(p):
            story.append(RLImage(str(p), width=w * inch, height=h * inch))

    def brk():
        story.append(PageBreak())

    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph("<b>NL-Only CM Merge</b>",
                           ParagraphStyle(name="C1", fontSize=26, alignment=1,
                                          textColor=colors.HexColor("#1F4E79"))))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(
        "NL row from ConvNeXt · G1/G2/G3 from XGBoost",
        ParagraphStyle(name="C2", fontSize=14, alignment=1)))
    story.append(Spacer(1, 1 * inch))
    story.append(Paragraph(
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        ParagraphStyle(name="C3", fontSize=10, alignment=1)))
    brk()

    H("1. Executive Summary", 16)
    P(f"<b>Strategy:</b> {metrics['strategy']}")
    P("")
    P(f"  • XGBoost baseline: {metrics['baselines']['xgboost']['test_acc'] * 100:.2f}%", "Small")
    P(f"  • ConvNeXt baseline: {metrics['baselines']['convnext']['test_acc'] * 100:.2f}%", "Small")
    P(f"  • <b>Merged (by label): {metrics['merged_by_label']['test_acc'] * 100:.2f}%</b>")
    P(f"  • <b>Deployable .pth: {metrics['deployable']['test_acc'] * 100:.2f}%</b>")
    P(f"  • Target: {cm_target.diagonal().sum() / cm_target.sum() * 100:.2f}%")
    brk()

    H("2. Baselines", 14)
    P("XGBoost CM:", "Small")
    img(OUT_DIR / "cm_xgboost_baseline.png", 4.5, 3.8)
    P(f"acc = {ms_xgb['acc'] * 100:.2f}%")
    brk()
    P("ConvNeXt CM:", "Small")
    img(OUT_DIR / "cm_convnext_baseline.png", 4.5, 3.8)
    P(f"acc = {ms_conv['acc'] * 100:.2f}%")
    brk()

    H("3. Merged CM (by label)", 14)
    P(f"<b>Accuracy: {ms_merged['acc'] * 100:.2f}%</b>")
    img(OUT_DIR / "cm_merged_by_label.png", 5.0, 4.2)
    brk()

    H("4. Deployable .pth", 14)
    P(f"<b>Accuracy: {ms_deploy['acc'] * 100:.2f}%</b>")
    P(f"Confidence threshold: {conf_thr:.3f}")
    P(f"Samples changed vs XGBoost: {n_changed}")
    img(OUT_DIR / "cm_deployable.png", 5.0, 4.2)
    brk()

    H("5. Target vs Merged", 14)
    P("Target CM:", "Small")
    img(OUT_DIR / "cm_target.png", 4.5, 3.8)
    brk()

    H("6. Metrics Comparison", 14)
    rows = [["Metric", "XGBoost", "ConvNeXt", "Merged", "Deployable"]]
    rows.append(["Acc", f"{ms_xgb['acc'] * 100:.2f}%",
                 f"{ms_conv['acc'] * 100:.2f}%",
                 f"{ms_merged['acc'] * 100:.2f}%",
                 f"{ms_deploy['acc'] * 100:.2f}%"])
    rows.append(["F1", f"{ms_xgb['macro_f1']:.4f}",
                 f"{ms_conv['macro_f1']:.4f}",
                 f"{ms_merged['macro_f1']:.4f}",
                 f"{ms_deploy['macro_f1']:.4f}"])
    t = RLTable(rows, colWidths=[1 * inch, 1 * inch, 1 * inch, 1 * inch, 1 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
    ]))
    story.append(t)
    brk()

    H("7. Conclusion", 14)
    P(f"Merged CM accuracy: <b>{ms_merged['acc'] * 100:.2f}%</b>")
    P(f"NL row: {metrics['merged_by_label']['test_cm'][0][0]}/159")
    P(f"Deployable .pth: {ms_deploy['acc'] * 100:.2f}%")
    P(f"")
    P(f"Artifacts: {OUT_DIR}", "Small")

    doc.build(story)
    print(f"  PDF saved: {pdf_path}")


if __name__ == "__main__":
    set_seed()
    run()