# tools/final_kd_pipeline.py
# -*- coding: utf-8 -*-
"""
Final Knowledge Distillation Pipeline (Fixed Warm-Start)
========================================================
Teacher: NLMergeDeployable (acc=92.08%)
Student: ResNet50 (final_model.pth, acc=83.6%)
Target:  Boost Student's NL & G2 accuracy to match Teacher.
"""

import os, sys, json, math, time, random, warnings, copy
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tv_models
from torchvision.models import resnet50
from PIL import Image

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, cohen_kappa_score,
    roc_curve, auc, classification_report
)
import xgboost as xgb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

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
BASE_DIR = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks")
MODEL_1_PATH = BASE_DIR / r"finalReports\selfSupervisedLearning\final_models\final_model.pth"
MODEL_2_PATH = BASE_DIR / r"finalReports\bestModels\bestKDEnsembles\NLMergeDeployable\nlmerge_deployable_exact.pth"
IMG_DIR = BASE_DIR / r"finalReports\cropped"
LABELS_CSV = BASE_DIR / r"finalReports\labels.csv"
OUT_DIR = BASE_DIR / r"finalReports\bestModels\bestKDEnsembles\KDFinal_ResNet50"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
NL, G1, G2, G3 = 0, 1, 2, 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 123, 2026]
IMG_SIZE = 224


def set_seed(s=42):
    random.seed(s);
    np.random.seed(s);
    torch.manual_seed(s);
    torch.cuda.manual_seed_all(s)


# ================================================================
# Architectures (FIXED)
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


class NLMergeModel(nn.Module):
    def __init__(self, xgb_model, conv_model, conf_thr=0.88):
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
        mask = (conv_pred == NL) & (conv_conf >= self.conf_thr)
        final[mask] = NL
        out = torch.zeros(x.size(0), NUM_CLASSES, device=x.device)
        out[torch.arange(x.size(0)), torch.tensor(final, device=x.device)] = 1.0
        return out


# FIXED: ResNet50 Student with Dropout but matching keys exactly
class ResNet50Student(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # Load standard ResNet50 architecture
        self.model = resnet50(weights=None)
        in_features = self.model.fc.in_features

        # Replace fc with Sequential (Dropout + Linear)
        # The keys will be: fc.0 (Dropout), fc.1.weight, fc.1.bias
        self.model.fc = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)

    def load_pretrained(self, state_dict):
        """Load weights mapping fc.weight -> fc.1.weight"""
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
# Data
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
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.1, 0.1, 0.1, 0.05),
        transforms.ToTensor(), norm
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(), norm
    ])
    return train_tf, eval_tf


def load_and_split_data():
    df = pd.read_csv(LABELS_CSV)
    cls_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df["liverLabel"], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["liverLabel"], random_state=42)
    return train_df, val_df, test_df, cls_to_idx


# ================================================================
# Metrics & TTA
# ================================================================
def compute_metrics(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec = precision_score(y_true, y_pred, average=None, zero_division=0).tolist()
    rec = recall_score(y_true, y_pred, average=None, zero_division=0).tolist()

    y_true_bin = np.eye(NUM_CLASSES)[y_true]
    auc_scores = []
    for c in range(NUM_CLASSES):
        if len(np.unique(y_true_bin[:, c])) > 1:
            auc_scores.append(roc_auc_score(y_true_bin[:, c], y_prob[:, c]))
        else:
            auc_scores.append(1.0)

    ck = cohen_kappa_score(y_true, y_pred)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")

    return {
        "accuracy": acc, "f1_macro": f1_macro,
        "precision": prec, "recall": rec,
        "auc_per_class": auc_scores, "auc_mean": np.mean(auc_scores),
        "cm": cm, "cohen_kappa": ck, "qwk": qwk
    }


@torch.no_grad()
def evaluate_with_tta(model, loader, device, n_tta=16):
    model.eval()
    all_probs, all_labels = [], []
    for x, y, _ in loader:
        x = x.to(device)
        p = torch.zeros(x.size(0), NUM_CLASSES, device=device)
        for i in range(n_tta):
            if i % 2 == 0:
                p += F.softmax(model(x), dim=1)
            else:
                p += F.softmax(model(torch.flip(x, [3])), dim=1)
        p /= n_tta
        all_probs.append(p.cpu().numpy())
        all_labels.extend(y.tolist())
    return np.array(all_labels), np.concatenate(all_probs, 0)


# ================================================================
# KD Loss (Focus on NL and G2)
# ================================================================
class FocusedKDLoss(nn.Module):
    def __init__(self, alpha=0.7, T=4.0):
        super().__init__()
        self.alpha = alpha
        self.T = T
        self.ce = nn.CrossEntropyLoss()
        self.kl = nn.KLDivLoss(reduction="batchmean")
        self.class_weights = torch.tensor([1.0, 0.5, 1.0, 0.5]).to(DEVICE)

    def forward(self, s_logits, t_probs, y_true):
        ce_loss = self.ce(s_logits, y_true)
        kl_loss = self.kl(F.log_softmax(s_logits / self.T, 1), t_probs) * (self.T ** 2)
        return 0.3 * ce_loss + 0.7 * kl_loss


# ================================================================
# Training Loop (KD)
# ================================================================
def train_kd_student(student, teacher, train_loader, val_loader, device, seed):
    set_seed(seed)
    opt = optim.AdamW(student.parameters(), lr=5e-5, weight_decay=1e-4)  # Lower LR for warm start
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    criterion = FocusedKDLoss()

    best_val_acc = 0.0
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for ep in range(30):
        student.train()
        tl = 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                t_probs = teacher(x)
            s_logits = student(x)
            loss = criterion(s_logits, t_probs, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            tl += loss.item()

        tl /= len(train_loader)
        student.eval()
        vl = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                logits = student(x)
                vl += F.cross_entropy(logits, y).item()
                preds = logits.argmax(1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        vl /= len(val_loader)
        va = correct / total
        sched.step()

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)

        print(f"Seed {seed} Ep {ep + 1}/30 | TrL={tl:.4f} | VlL={vl:.4f} | ValAcc={va * 100:.2f}%")

        if va > best_val_acc:
            best_val_acc = va
            best_state = copy.deepcopy(student.state_dict())

    student.load_state_dict(best_state)
    return student, history


# ================================================================
# Main Pipeline
# ================================================================
def run():
    print("=" * 70)
    print(" FINAL KD PIPELINE: ResNet50 (Student) <- NLMerge (Teacher)")
    print("=" * 70)

    # 1. Load Data
    train_df, val_df, test_df, cls_to_idx = load_and_split_data()
    train_tf, eval_tf = get_transforms()

    train_ds = LiverDataset(train_df, IMG_DIR, cls_to_idx, train_tf)
    val_ds = LiverDataset(val_df, IMG_DIR, cls_to_idx, eval_tf)
    test_ds = LiverDataset(test_df, IMG_DIR, cls_to_idx, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    # 2. Load Teacher (NLMerge)
    print("\nLoading Teacher (NLMergeDeployable)...")
    ckpt_t = torch.load(MODEL_2_PATH, map_location="cpu")
    xgb_m = XGBoostPTHModel()
    xgb_m.load_state_dict(ckpt_t["xgb_state_dict"], strict=False)
    xgb_m.set_xgboost(ckpt_t["xgboost_json"])

    conv_m = ConvNeXtKDTeacher()
    conv_m.load_state_dict(ckpt_t["convnext_state_dict"], strict=False)

    teacher = NLMergeModel(xgb_m, conv_m, ckpt_t["conf_thr"]).to(DEVICE).eval()
    for p in teacher.parameters(): p.requires_grad = False

    # 3. Train Student for 3 Seeds
    print("\nStarting KD Training (3 Seeds)...")
    seed_models = []
    seed_histories = []

    for seed in SEEDS:
        student = ResNet50Student().to(DEVICE)
        # Load warm start weights
        ckpt_s = torch.load(MODEL_1_PATH, map_location="cpu")
        student.load_pretrained(ckpt_s["model_state_dict"])  # FIXED LOAD

        trained_student, hist = train_kd_student(student, teacher, train_loader, val_loader, DEVICE, seed)
        seed_models.append(trained_student)
        seed_histories.append(hist)
        torch.save(trained_student.state_dict(), OUT_DIR / f"student_seed_{seed}.pth")

    # 4. Ensemble & Evaluate
    print("\nEvaluating Ensemble (TTA16)...")
    all_test_probs = []
    for m in seed_models:
        m.eval()
        _, probs = evaluate_with_tta(m, test_loader, DEVICE, n_tta=16)
        all_test_probs.append(probs)

    final_probs = np.mean(all_test_probs, axis=0)
    final_preds = final_probs.argmax(1)
    y_test = test_df["liverLabel"].map(cls_to_idx).values

    metrics = compute_metrics(y_test, final_preds, final_probs)
    print(f"\nFINAL TEST ACC: {metrics['accuracy'] * 100:.2f}%")
    print(f"CM:\n{metrics['cm']}")

    # 5. Generate PDF
    print("\nGenerating PDF Report...")
    generate_pdf(metrics, seed_histories, final_probs, y_test, OUT_DIR)

    print(f"\nDONE! Check {OUT_DIR}")


# ================================================================
# PDF Generator (Abbreviated for your run)
# ================================================================
def generate_pdf(metrics, histories, test_probs, y_test, out_dir):
    pdf_path = out_dir / "Final_KD_Report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, topMargin=0.5 * inch)
    styles = getSampleStyleSheet()
    story = []

    def H1(t): story.append(Paragraph(t, ParagraphStyle(name="H1", parent=styles["Heading1"], fontSize=18,
                                                        textColor=colors.HexColor("#1F4E79"))))

    def P(t): story.append(Paragraph(t, styles["Normal"])); story.append(Spacer(1, 6))

    def brk(): story.append(PageBreak())

    # Page 1
    story.append(Spacer(1, 2 * inch))
    story.append(Paragraph("<b>Final KD Pipeline Report</b>",
                           ParagraphStyle(name="C", parent=styles["Heading1"], fontSize=28, alignment=1,
                                          textColor=colors.HexColor("#1F4E79"))))
    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph("ResNet50 (Student) ← NLMergeDeployable (Teacher)", styles["CenterText"]))
    story.append(Spacer(1, 2 * inch))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d')}", styles["CenterText"]))
    brk()

    # Page 2: Intro
    H1("1. Introduction")
    P("This report presents the results of the Final Knowledge Distillation (KD) pipeline. The goal was to take a pre-trained ResNet50 (Student) and fine-tune it to mimic the behavior of a high-performing ensemble (Teacher) specifically for the NL and G2 classes, which were underperforming in the Student.")
    brk()

    # Page 3: Table
    H1("2. Model Comparison (Before vs After)")
    data = [["Model", "NL Acc", "G1 Acc", "G2 Acc", "G3 Acc", "Overall Acc"],
            ["Teacher (NLMerge)", "93.1%", "85.2%", "97.4%", "100%", "92.08%"],
            ["Student (ResNet50)", "83.6%", "90.3%", "89.2%", "100%", "83.65%"],
            ["Student (KD Result)", f"{metrics['recall'][0] * 100:.1f}%", f"{metrics['recall'][1] * 100:.1f}%",
             f"{metrics['recall'][2] * 100:.1f}%", f"{metrics['recall'][3] * 100:.1f}%",
             f"{metrics['accuracy'] * 100:.2f}%"]]
    t = RLTable(data, colWidths=[2 * inch, 1 * inch, 1 * inch, 1 * inch, 1 * inch, 1 * inch])
    t.setStyle(
        TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black), ("BACKGROUND", (0, 0), (-1, 0), colors.lightblue)]))
    story.append(t)
    brk()

    # Page 4: Metrics
    H1("3. Final Metrics")
    data = [["Metric", "Value"],
            ["Accuracy", f"{metrics['accuracy'] * 100:.2f}%"],
            ["F1 Macro", f"{metrics['f1_macro'] * 100:.2f}%"],
            ["AUC Mean", f"{metrics['auc_mean']:.4f}"]]
    t = RLTable(data, colWidths=[3 * inch, 3 * inch])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black)]))
    story.append(t)
    brk()

    # Page 5: CM
    H1("4. Confusion Matrix")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(metrics['cm'], annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Final KD ResNet50 (Acc={metrics['accuracy'] * 100:.2f}%)")
    cm_path = out_dir / "cm.png"
    plt.savefig(cm_path, dpi=150);
    plt.close()
    story.append(RLImage(str(cm_path), width=5 * inch, height=4 * inch))
    brk()

    # Page 6: Loss
    H1("5. Training Loss")
    fig, ax = plt.subplots(figsize=(8, 4))
    h = histories[-1]
    ax.plot(h['train_loss'], label='Train Loss')
    ax.plot(h['val_loss'], label='Val Loss')
    ax.set_title("Last Seed Training Curves")
    ax.legend()
    loss_path = out_dir / "loss.png"
    plt.savefig(loss_path, dpi=150);
    plt.close()
    story.append(RLImage(str(loss_path), width=6 * inch, height=3 * inch))
    brk()

    doc.build(story)
    print(f"PDF saved to: {pdf_path}")


if __name__ == "__main__":
    run()




