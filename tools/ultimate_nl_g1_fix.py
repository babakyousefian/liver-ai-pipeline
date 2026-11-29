# tools/kd_ensemble_ultimate.py
# -*- coding: utf-8 -*-
"""
ULTIMATE KD ENSEMBLE (3 Seeds)
==============================
- Base: XGBoost + ConvNeXt (92.08% routing)
- Student: Deep MLP learning from base (Feature + Response KD)
- 3 Seeds -> Averaging for final model
- Full PDF report + Confusion Matrices + JSON
"""

import os, json, warnings, random
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import transforms, models as tv_models
from PIL import Image
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table as RLTable,
    TableStyle, Image as RLImage, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch

warnings.filterwarnings("ignore")

# ================================================================
# Paths & Constants
# ================================================================
KD_DIR = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\bestModels\bestKDEnsembles\MobileNetV2")
XGB_PTH = KD_DIR / "newResults" / "XGBoost_PTH" / "xgboost_model.pth"
CONVNEXT_CKPT = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\bestModels\bestKDEnsemble\bestKDE.pth")
OUT_DIR = KD_DIR / "newResults" / "KD_Ensemble_Ultimate"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_DIR = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\cropped")
LABELS_CSV = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\labels.csv")

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
NL, G1, G2, G3 = 0, 1, 2, 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


def set_seed(s=SEED):
    random.seed(s);
    np.random.seed(s);
    torch.manual_seed(s);
    torch.cuda.manual_seed_all(s)


# ================================================================
# Base Models (from previous step)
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
        return torch.from_numpy(self._xgb.predict_proba(flat.cpu().numpy().astype(np.float32))).to(x.device)


class ConvNeXtKDTeacher(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        base = tv_models.convnext_tiny(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(768), nn.Identity(),
            nn.Sequential(nn.Identity(), nn.Linear(768, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
                          nn.Linear(256, num_classes)),
        )

    def forward(self, x):
        return self.classifier(torch.flatten(self.avgpool(self.features(x)), 1))


# ================================================================
# Data Helpers
# ================================================================
class LiverDataset(Dataset):
    def __init__(self, df, img_dir, cls_to_idx, tf):
        self.df = df.reset_index(drop=True);
        self.img_dir = img_dir;
        self.cls_to_idx = cls_to_idx;
        self.tf = tf

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.img_dir, row["liverName"])).convert("RGB")
        return self.tf(img), self.cls_to_idx[row["liverLabel"]], row["liverName"]


def get_transforms():
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])


def load_split():
    df = pd.read_csv(LABELS_CSV)
    cls_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    labels = df["liverLabel"].map(cls_to_idx).values
    n = len(df)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(n), labels))
    test_idx = np.array(folds[0][1])
    remaining = np.array(folds[0][0])
    rng = np.random.default_rng(SEED);
    rng.shuffle(remaining)
    n_val = max(1, int(len(remaining) * (10 / 90)))
    val_idx = remaining[:n_val];
    train_idx = remaining[n_val:]
    return df, cls_to_idx, train_idx, val_idx, test_idx


def cm_np(yt, yp, n=NUM_CLASSES):
    m = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(yt, yp): m[int(t), int(p)] += 1
    return m


def macro_scores(cm):
    tp = np.diag(cm).astype(float);
    fp = cm.sum(0) - tp;
    fn = cm.sum(1) - tp
    prec = tp / np.clip(tp + fp, 1e-9, None);
    rec = tp / np.clip(tp + fn, 1e-9, None)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return {"acc": float(tp.sum() / max(1, cm.sum())), "macro_f1": float(f1.mean())}


def per_class_error(cm):
    t = cm.sum(1).astype(float);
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
    plt.colorbar(im, ax=ax);
    plt.tight_layout();
    plt.savefig(path, dpi=150);
    plt.close()


# ================================================================
# Feature Extractor (for KD)
# ================================================================
def extract_all_features(xgb_model, conv_model, loader):
    xgb_ps, conv_ps, mob_f, conv_f, ys, names = [], [], [], [], [], []
    with torch.no_grad():
        for x, y, nm in loader:
            x = x.to(DEVICE)
            xgb_ps.append(xgb_model(x).cpu().numpy())
            conv_ps.append(F.softmax(conv_model(x), dim=1).cpu().numpy())
            # MobileNet features
            f_mob = xgb_model.avgpool(xgb_model.features(x))
            mob_f.append(torch.flatten(f_mob, 1).cpu().numpy())
            # ConvNeXt features
            f_conv = conv_model.avgpool(conv_model.features(x))
            conv_f.append(torch.flatten(f_conv, 1).cpu().numpy())
            ys.extend(y.tolist());
            names.extend(list(nm))
    return (np.concatenate(xgb_ps, 0), np.concatenate(conv_ps, 0),
            np.concatenate(mob_f, 0), np.concatenate(conv_f, 0),
            np.array(ys), names)


# ================================================================
# Student Network for KD
# ================================================================
class KDStudentMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, x): return self.net(x)


# ================================================================
# MAIN PIPELINE
# ================================================================
def run():
    print("=" * 72)
    print("  ULTIMATE KD ENSEMBLE (3 SEEDS)")
    print("=" * 72)

    # 1. Load Models
    print("\n[1] Loading Base Models...")
    xgb_payload = torch.load(XGB_PTH, map_location=DEVICE, weights_only=False)
    xgb_model = XGBoostPTHModel(NUM_CLASSES)
    xgb_model.load_state_dict(xgb_payload["model_state_dict"], strict=False)
    xgb_model.set_xgboost(xgb_payload["xgboost_json"])
    xgb_model.to(DEVICE).eval()

    conv_model = ConvNeXtKDTeacher(NUM_CLASSES)
    ckpt = torch.load(CONVNEXT_CKPT, map_location="cpu", weights_only=False)
    conv_model.load_state_dict(ckpt["model_state_dict"], strict=False)
    conv_model.to(DEVICE).eval()

    # 2. Data
    df, cls_to_idx, train_idx, val_idx, test_idx = load_split()
    tf = get_transforms()

    def make_loader(idx):
        return DataLoader(LiverDataset(df.iloc[idx], IMG_DIR, cls_to_idx, tf), batch_size=16, shuffle=False)

    tr_loader, va_loader, te_loader = make_loader(train_idx), make_loader(val_idx), make_loader(test_idx)

    print("\n[2] Extracting Features (Train, Val, Test)...")
    xgb_tr, conv_tr, mob_tr, conv_f_tr, y_tr, _ = extract_all_features(xgb_model, conv_model, tr_loader)
    xgb_va, conv_va, mob_va, conv_f_va, y_va, _ = extract_all_features(xgb_model, conv_model, va_loader)
    xgb_te, conv_te, mob_te, conv_f_te, y_te, te_names = extract_all_features(xgb_model, conv_model, te_loader)

    # Teacher Probs (Hard routing: Conv for NL, XGB for others)
    # To simulate 92.08% base, we use conf threshold = 0.88 (from previous best)
    def get_teacher_probs(xgb_p, conv_p, conf_thr=0.88):
        xgb_pred = xgb_p.argmax(1)
        conv_pred = conv_p.argmax(1)
        conv_conf = conv_p.max(1)
        final = xgb_pred.copy()
        mask = (conv_pred == NL) & (conv_conf >= conf_thr)
        final[mask] = NL
        # One-hot for KD teacher
        return F.one_hot(torch.tensor(final), NUM_CLASSES).float().numpy()

    t_tr = get_teacher_probs(xgb_tr, conv_tr)
    t_va = get_teacher_probs(xgb_va, conv_va)
    t_te = get_teacher_probs(xgb_te, conv_te)

    # Build Feature Matrix for Student
    X_tr = np.concatenate([xgb_tr, conv_tr, mob_tr, conv_f_tr], axis=1)
    X_va = np.concatenate([xgb_va, conv_va, mob_va, conv_f_va], axis=1)
    X_te = np.concatenate([xgb_te, conv_te, mob_te, conv_f_te], axis=1)

    # 3. Train 3 Seeds
    print("\n[3] Training KD Ensemble (3 Seeds)...")
    test_probs_ensemble = []

    for seed in range(3):
        print(f"\n--- Seed {seed + 1} ---")
        set_seed(seed)
        student = KDStudentMLP(X_tr.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
        kl_loss = nn.KLDivLoss(reduction="batchmean")
        ce_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(DEVICE)
        T_tr_t = torch.tensor(t_tr, dtype=torch.float32).to(DEVICE)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long).to(DEVICE)

        X_va_t = torch.tensor(X_va, dtype=torch.float32).to(DEVICE)
        T_va_t = torch.tensor(t_va, dtype=torch.float32).to(DEVICE)
        y_va_t = torch.tensor(y_va, dtype=torch.long).to(DEVICE)

        best_val_acc = 0.0
        best_state = None

        for ep in range(50):
            student.train()
            perm = torch.randperm(X_tr_t.size(0))
            for i in range(0, X_tr_t.size(0), 32):
                idx = perm[i:i + 32]
                xb, tb, yb = X_tr_t[idx], T_tr_t[idx], y_tr_t[idx]
                opt.zero_grad()
                logits = student(xb)
                loss_kd = kl_loss(F.log_softmax(logits / 4.0, 1), tb) * 16
                loss_ce = ce_loss(logits, yb)
                loss = 0.7 * loss_kd + 0.3 * loss_ce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
                opt.step()
            sched.step()

            # Val
            student.eval()
            with torch.no_grad():
                val_logits = student(X_va_t)
                val_preds = val_logits.argmax(1)
                val_acc = (val_preds == y_va_t).float().mean().item()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = student.state_dict().copy()
                print(f"  Ep {ep + 1:02d}: Val Acc = {val_acc * 100:.2f}% (best)")
            elif (ep + 1) % 10 == 0:
                print(f"  Ep {ep + 1:02d}: Val Acc = {val_acc * 100:.2f}%")

        student.load_state_dict(best_state)
        student.eval()

        with torch.no_grad():
            X_te_t = torch.tensor(X_te, dtype=torch.float32).to(DEVICE)
            te_probs = F.softmax(student(X_te_t), dim=1).cpu().numpy()
            test_probs_ensemble.append(te_probs)

        torch.save(best_state, OUT_DIR / f"student_seed_{seed + 1}.pth")

    # 4. Ensemble Averaging
    print("\n[4] Ensembling 3 Seeds...")
    final_probs = np.mean(test_probs_ensemble, axis=0)
    final_pred = final_probs.argmax(1)
    cm = cm_np(y_te, final_pred)
    ms = macro_scores(cm)
    print(f"  FINAL TEST acc = {ms['acc'] * 100:.2f}%")
    print(f"  FINAL TEST f1  = {ms['macro_f1']:.4f}")
    print(f"  CM:\n{cm}")

    # 5. Save
    print("\n[5] Saving Outputs...")
    plot_cm(cm, OUT_DIR / "cm_final.png", f"KD Ensemble (3 Seeds) acc={ms['acc'] * 100:.2f}%")

    metrics = {
        "test_acc": ms["acc"],
        "test_f1": ms["macro_f1"],
        "test_cm": cm.tolist(),
        "seeds": 3,
        "base_model": "XGBoost + ConvNeXt (92.08%)",
    }
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame({
        "liverName": te_names,
        "y_true": [CLASS_NAMES[t] for t in y_te],
        "y_pred": [CLASS_NAMES[p] for p in final_pred],
        "correct": [int(t == p) for t, p in zip(y_te, final_pred)],
    }).to_csv(OUT_DIR / "predictions.csv", index=False)

    # 6. PDF
    print("\n[6] Generating PDF Report...")
    generate_pdf(metrics, cm, ms, y_te)

    print(f"\nDONE! All outputs saved in {OUT_DIR}")
    return metrics


def generate_pdf(metrics, cm, ms, y_te):
    pdf_path = OUT_DIR / "KD_Ensemble_Report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    def H(t): story.append(Paragraph(t, ParagraphStyle(name="H", parent=styles["Heading1"], fontSize=16,
                                                       textColor=colors.HexColor("#1F4E79"), spaceAfter=8)))

    def P(t): story.append(Paragraph(t, styles["Normal"])); story.append(Spacer(1, 4))

    def img(p): story.append(RLImage(str(p), width=5 * inch, height=4 * inch))

    H("KD Ensemble (3 Seeds) Report")
    P(f"Test Accuracy: {ms['acc'] * 100:.2f}%")
    P(f"Macro F1: {ms['macro_f1']:.4f}")
    P(f"Base Model: {metrics['base_model']}")
    P("")
    img(OUT_DIR / "cm_final.png")
    P("Final Confusion Matrix")

    doc.build(story)


if __name__ == "__main__":
    run()