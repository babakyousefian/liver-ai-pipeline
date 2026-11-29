# tools/convnext_from_nlmerge.py
# -*- coding: utf-8 -*-
"""
Distill NLMergeModel (ConvNeXt + XGBoost) → single ConvNeXt
===========================================================
Target: reach merged_cm accuracy (93.58%) with a single ConvNeXt.

Teacher = NLMergeModel
  - ConvNeXt part (frozen) → for NL + feature KD
  - XGBoost part (frozen)  → for G1/G2/G3 predictions
  - merge rule → soft target probs

Student = ConvNeXt-Tiny (warm-start from teacher's convnext part)

Loss:
  α·KL(student, merge_soft_target) + β·CE(hard) + γ·FeatureMSE

Uses clinically-valid TTA (NO rotation/flip/color jitter).

Usage:
    python tools/convnext_from_nlmerge.py --epochs 40 --lr 5e-5 --patience 12
"""

from __future__ import annotations
import os, sys, json, math, time, random, argparse, warnings, traceback
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tv_models
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

# ---------------- tqdm ----------------
try:
    from tqdm import tqdm as _tqdm
    from functools import partial
    tqdm = partial(_tqdm, file=sys.stdout)
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(x, **kw): return x

# ---------------- matplotlib ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- xgboost ----------------
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️ xgboost not installed: pip install xgboost")


# ================================================================
# Paths
# ================================================================
NL_MERGE_CKPT = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\MobileNetV2"
    r"\newResults\finalWSV\nl_merged_model.pth"
)
IMG_DIR = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\cropped"
)
LABELS_CSV = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\labels.csv"
)
OUT_DIR = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles"
    r"\ConvNeXtFromNLMerge"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================
# Architectures
# ================================================================
class ConvNeXtStudent(nn.Module):
    """Same architecture as the teacher's convnext_state_dict."""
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
    """
    The xgb_state_dict uses keys 'features.0.0.weight', ... — this is
    a MobileNetV2-like feature extractor (same prefix as ConvNeXt but
    different shapes). We rebuild it flexibly: try mobilenet_v2.features.
    """
    def __init__(self):
        super().__init__()
        base = tv_models.mobilenet_v2(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        f = self.avgpool(self.features(x))
        return torch.flatten(f, 1)  # (B, 1280)


# ================================================================
# NLMergeModel teacher wrapper
# ================================================================
class NLMergeModel(nn.Module):
    """
    Rebuilds the teacher. Two parts:
      - convnext: ConvNeXtStudent (used for NL and as feature teacher)
      - cnn_feat: CNNFeatureExtractor + XGBoost (used for G1/G2/G3)
    Merge:
      - if convnext NL-prob >= conf_thr → NL
      - else → take argmax from XGBoost, but replace NL with 2nd best of convnext
    For distillation we also return a SOFT target:
      soft_target = merge rule applied at the probability level
    """
    def __init__(self, conf_thr=0.88):
        super().__init__()
        self.conf_thr = conf_thr
        self.convnext = ConvNeXtStudent()
        self.cnn_feat = CNNFeatureExtractor()
        self.xgb_model = None  # loaded separately (not a torch module)

    def set_xgb(self, xgb_model):
        self.xgb_model = xgb_model

    def forward(self, x):
        conv_logits = self.convnext(x)
        conv_probs = F.softmax(conv_logits, dim=1)
        return conv_logits, conv_probs


# ================================================================
# Load teacher checkpoint
# ================================================================
def load_teacher_ckpt():
    print("Loading teacher:", NL_MERGE_CKPT)
    ckpt = torch.load(NL_MERGE_CKPT, map_location="cpu", weights_only=False)
    print("Top-level keys:", list(ckpt.keys()))

    # ---- rebuild convnext part ----
    conv = ConvNeXtStudent()
    sd = ckpt["convnext_state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    r = conv.load_state_dict(sd, strict=False)
    miss = [k for k in r.missing_keys if "num_batches_tracked" not in k]
    print(f"  convnext loaded: missing={len(miss)} unexpected={len(r.unexpected_keys)}")
    if miss[:3]:
        print(f"    missing[:3]={miss[:3]}")

    # ---- rebuild cnn_feat part ----
    cnn = CNNFeatureExtractor()
    sd2 = ckpt["xgb_state_dict"]
    sd2 = {k.replace("module.", ""): v for k, v in sd2.items()}
    r2 = cnn.load_state_dict(sd2, strict=False)
    miss2 = [k for k in r2.missing_keys if "num_batches_tracked" not in k]
    print(f"  cnn_feat loaded: missing={len(miss2)} unexpected={len(r2.unexpected_keys)}")
    if miss2[:3]:
        print(f"    missing[:3]={miss2[:3]}")

    # ---- XGBoost ----
    xgb_model = None
    if HAS_XGB and "xgboost_json" in ckpt:
        try:
            booster = xgb.Booster()
            booster.load_model(bytearray(ckpt["xgboost_json"], encoding="utf-8"))
            xgb_model = booster
            print(f"  xgboost loaded: {booster.num_boosted_rounds()} rounds")
        except Exception as e:
            print(f"  xgboost load failed: {e}")

    return {
        "ckpt": ckpt,
        "convnext": conv,
        "cnn_feat": cnn,
        "xgb": xgb_model,
        "conf_thr": ckpt.get("conf_thr", 0.88),
        "class_names": ckpt.get("class_names", CLASS_NAMES),
        "merged_acc": ckpt.get("merged_acc", None),
        "merged_cm": ckpt.get("merged_cm", None),
    }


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
        return self.tf(img), self.cls_to_idx[row["liverLabel"]], row["liverName"]


def get_transforms(img_size=224, train=True):
    norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            # clinically-safe augmentation for liver ultrasound:
            transforms.RandomAffine(degrees=0, translate=(0.03, 0.03),
                                    scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.05, contrast=0.05),
            transforms.ToTensor(), norm,
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), norm,
    ])


def make_split():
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
    n_val = max(1, int(len(remaining) * (0.10 / 0.90)))
    val_idx = remaining[:n_val]
    train_idx = remaining[n_val:]
    return df, cls_to_idx, train_idx, val_idx, test_idx


# ================================================================
# Teacher soft-target via merge rule
# ================================================================
@torch.no_grad()
def teacher_soft_target(teacher, x, return_convnext_features=False):
    """
    x: (B, 3, H, W) → merged soft-target probs (B, 4)
    Also returns convnext logits + features.
    """
    conv = teacher["convnext"].to(DEVICE).eval()
    cnn_feat = teacher["cnn_feat"].to(DEVICE).eval()
    xgb_model = teacher["xgb"]
    conf_thr = teacher["conf_thr"]

    conv_logits, conv_feat = conv(x, return_features=True)
    conv_probs = F.softmax(conv_logits, dim=1)  # (B, 4)

    # xgb probs
    xgb_probs = None
    if xgb_model is not None:
        try:
            feats = cnn_feat(x).cpu().numpy()  # (B, 1280)
            dm = xgb.DMatrix(feats)
            xgb_probs = xgb_model.predict(dm)  # (B, 4)
            if xgb_probs.ndim == 1:
                # fallback: single-class model
                xgb_probs = np.tile(xgb_probs[:, None], (1, NUM_CLASSES))
            xgb_probs = torch.tensor(xgb_probs, device=DEVICE, dtype=torch.float32)
            xgb_probs = xgb_probs / xgb_probs.sum(1, keepdim=True).clamp_min(1e-9)
        except Exception as e:
            print(f"    xgb predict failed: {e}")
            xgb_probs = None

    if xgb_probs is None:
        return conv_probs, conv_logits, conv_feat

    # merge rule:
    #   if conv says NL with conf >= thr → take conv probs directly
    #   else → take xgb probs but overwrite NL column with conv's NL prob
    merged = xgb_probs.clone()
    conv_nl_prob = conv_probs[:, 0]
    merged[:, 0] = conv_nl_prob
    # renormalize
    merged = merged / merged.sum(1, keepdim=True).clamp_min(1e-9)

    # confidence-gated: if conv is very confident about NL → use conv only
    confident_nl = (conv_nl_prob >= conf_thr)
    merged[confident_nl] = conv_probs[confident_nl]

    return merged, conv_logits, conv_feat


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
            "per_class_rec": rec.tolist(),
            "per_class_f1": f1.tolist()}


# ================================================================
# Clinically-valid TTA
# ================================================================
def _tz(im, z):
    w, h = im.size
    nw, nh = int(w*z), int(h*z)
    l = (w-nw)//2; t = (h-nh)//2
    return im.crop((l, t, l+nw, t+nh))

def _ms(im, s, tgt=224):
    return im.resize((s, s), Image.BILINEAR).resize((tgt, tgt), Image.BILINEAR)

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
    tf.append(transforms.Compose([
        transforms.Lambda(lambda im: _ms(im, 256, img_size)), to_t]))
    tf.append(transforms.Compose([
        transforms.Lambda(lambda im: _ms(im, 288, img_size)), to_t]))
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
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _tz(im, 0.95)),
        transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _br(im, 1.05)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _bl(im, 0.4)),
        transforms.Lambda(lambda im: _ct(im, 1.05)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _tz(im, 0.90)),
        transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _bl(im, 0.4)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _br(im, 1.05)),
        transforms.Lambda(lambda im: _ct(im, 1.05)), to_t]))
    tf.append(transforms.Compose([transforms.Resize((img_size,img_size)),
        transforms.Lambda(lambda im: _br(im, 0.95)),
        transforms.Lambda(lambda im: _ct(im, 0.95)), to_t]))
    return tf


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
def evaluate_tta(model, loader, n_tta=16, img_size=224):
    model.eval().to(DEVICE)
    tfs = build_valid_tta(img_size)[:n_tta]
    yt, yp, probs = [], [], []
    for imgs, ys in loader:
        B = len(imgs)
        p = torch.zeros(B, NUM_CLASSES, device=DEVICE)
        for tf in tfs:
            x = torch.stack([tf(im) for im in imgs], 0).to(DEVICE)
            lg = model(x)
            if isinstance(lg, tuple): lg = lg[0]
            p += F.softmax(lg, 1)
        p /= len(tfs)
        probs.append(p.cpu())
        yp += p.argmax(1).cpu().tolist()
        yt += ys.tolist()
    return {"y_true": yt, "y_pred": yp,
            "probs": torch.cat(probs, 0).numpy(), "n_tta": len(tfs)}


# ================================================================
# Training
# ================================================================
def train(args):
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    print("=" * 78)
    print("  Distill NLMergeModel → ConvNeXt (single unit)")
    print("=" * 78)
    print(f"Device: {DEVICE}")

    # ---- load teacher ----
    teacher = load_teacher_ckpt()

    # ---- build student ----
    student = ConvNeXtStudent()
    # warm-start from teacher's convnext part
    sd = teacher["ckpt"]["convnext_state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    student.load_state_dict(sd, strict=False)
    student.to(DEVICE)
    print("Student warm-started from teacher's convnext part")

    # ---- data ----
    df, cls_to_idx, train_idx, val_idx, test_idx = make_split()
    train_tf = get_transforms(train=True)
    eval_tf  = get_transforms(train=False)
    train_ds = LiverDataset(df.iloc[train_idx], IMG_DIR, cls_to_idx, train_tf)
    val_ds   = LiverDataset(df.iloc[val_idx],   IMG_DIR, cls_to_idx, eval_tf)
    test_ds  = LiverDataset(df.iloc[test_idx],  IMG_DIR, cls_to_idx, eval_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    # ---- optimizer ----
    optimizer = torch.optim.AdamW(student.parameters(),
                                  lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                       T_max=total_steps)

    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    kl = nn.KLDivLoss(reduction="batchmean")
    T = args.T

    # feature projector: student (768) → teacher convnext (768) same dim
    # so no projection needed

    best_val_acc = -1.0
    patience_cnt = 0
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "gap": [],
            "val_f1": []}

    for ep in range(1, args.epochs + 1):
        student.train()
        tl, tc, tn = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Ep {ep:3d}/{args.epochs}",
                    disable=not HAS_TQDM, ncols=110, leave=False)

        for x, y, _ in pbar:
            x, y = x.to(DEVICE), y.to(DEVICE)

            # ---- teacher soft target via merge rule ----
            soft_tgt, t_logits, t_feat = teacher_soft_target(teacher, x)

            # ---- student forward ----
            s_logits, s_feat = student(x, return_features=True)

            # ---- loss: KL + CE + feature ----
            kl_l = kl(F.log_softmax(s_logits / T, 1),
                      soft_tgt.clamp_min(1e-9)) * T * T
            ce_l = ce(s_logits, y)
            feat_l = F.mse_loss(s_feat, t_feat.detach())

            loss = (args.alpha * kl_l
                    + args.beta * ce_l
                    + args.gamma * feat_l)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step(); sched.step()

            tl += loss.item() * x.size(0)
            tc += (s_logits.argmax(1) == y).sum().item()
            tn += x.size(0)
            if HAS_TQDM:
                pbar.set_postfix({"loss": f"{tl/max(1,tn):.4f}",
                                   "acc": f"{tc/max(1,tn):.4f}",
                                   "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})
        tl /= max(1, tn); ta = tc / max(1, tn)

        # ---- val ----
        student.eval()
        vl, nv = 0.0, 0
        yt_all, yp_all = [], []
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                soft_tgt, _, _ = teacher_soft_target(teacher, x)
                s_logits = student(x)
                kl_l = kl(F.log_softmax(s_logits / T, 1),
                          soft_tgt.clamp_min(1e-9)) * T * T
                vl += kl_l.item() * x.size(0)
                nv += x.size(0)
                yp_all += s_logits.argmax(1).cpu().tolist()
                yt_all += y.tolist()
        vl /= max(1, nv)
        cm = cm_np(yt_all, yp_all)
        ms = macro_scores(cm)
        gap = ta - ms["acc"]

        hist["train_loss"].append(tl)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(ms["acc"])
        hist["val_f1"].append(ms["macro_f1"])
        hist["gap"].append(gap)

        print(f"Ep {ep:3d}/{args.epochs} | trL={tl:.4f} vlL={vl:.4f} | "
              f"trA={ta:.4f} valA={ms['acc']:.4f} F1={ms['macro_f1']:.4f} "
              f"| gap={gap:+.4f}")

        if ms["acc"] > best_val_acc + 1e-4:
            best_val_acc = ms["acc"]
            patience_cnt = 0
            ckpt_path = OUT_DIR / "convnext_from_nlmerge_best.pth"
            torch.save({
                "model_state_dict": student.state_dict(),
                "class_names": CLASS_NAMES,
                "num_classes": NUM_CLASSES,
                "epoch": ep,
                "val_acc": best_val_acc,
                "val_f1": ms["macro_f1"],
                "config": vars(args),
            }, ckpt_path)
            print(f"  NEW BEST val_acc={best_val_acc:.4f} -> {ckpt_path}")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"Early stop at ep {ep}")
                break

    # ---- load best + test eval ----
    ckpt = torch.load(OUT_DIR / "convnext_from_nlmerge_best.pth",
                      map_location="cpu", weights_only=False)
    student.load_state_dict(ckpt["model_state_dict"], strict=False)
    student.to(DEVICE).eval()

    print("\n" + "=" * 78)
    print("  TEST EVAL")
    print("=" * 78)
    test_tta_ds = TTAImageDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx)
    test_tta_loader = DataLoader(test_tta_ds, batch_size=16, shuffle=False,
                                 num_workers=0, collate_fn=_collate_pil)

    # base
    print("\n[Base, 1 forward]")
    ev_base = evaluate_tta(student, test_tta_loader, n_tta=1)
    cm_base = cm_np(ev_base["y_true"], ev_base["y_pred"])
    ms_base = macro_scores(cm_base)
    print(f"  acc={ms_base['acc']*100:.2f}%  f1={ms_base['macro_f1']:.4f}")
    print(f"  cm=\n{cm_base}")

    # TTA-16 (clinically valid)
    print("\n[TTA-16, clinically valid]")
    ev_tta = evaluate_tta(student, test_tta_loader, n_tta=16)
    cm_tta = cm_np(ev_tta["y_true"], ev_tta["y_pred"])
    ms_tta = macro_scores(cm_tta)
    print(f"  acc={ms_tta['acc']*100:.2f}%  f1={ms_tta['macro_f1']:.4f}")
    print(f"  cm=\n{cm_tta}")

    # bootstrap CI
    rng = np.random.default_rng(SEED)
    best_ev = ev_tta if ms_tta["acc"] >= ms_base["acc"] else ev_base
    best_name = "TTA-16" if best_ev is ev_tta else "Base"
    yt = np.array(best_ev["y_true"]); yp = np.array(best_ev["y_pred"])
    n = len(yt); accs = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        accs.append((yt[idx] == yp[idx]).mean())
    accs = np.array(accs)
    ci = (np.percentile(accs, 2.5), np.percentile(accs, 97.5))
    print(f"\n[CI95 on {best_name}] acc={accs.mean()*100:.2f}% "
          f"CI=[{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]")

    # ---- save metrics ----
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump({
            "best_val_acc": best_val_acc,
            "eval_base": {"acc": ms_base["acc"],
                          "macro_f1": ms_base["macro_f1"],
                          "cm": cm_base.tolist()},
            "eval_tta16": {"acc": ms_tta["acc"],
                           "macro_f1": ms_tta["macro_f1"],
                           "cm": cm_tta.tolist()},
            "ci95_acc": list(ci),
            "history": hist,
            "config": vars(args),
            "teacher_merged_acc": teacher["merged_acc"],
        }, f, indent=2)
    with open(OUT_DIR / "history.json", "w") as f:
        json.dump(hist, f, indent=2)

    # ---- plots ----
    ep_arr = np.arange(1, len(hist["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(ep_arr, hist["train_loss"], label="train")
    axes[0].plot(ep_arr, hist["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True)
    axes[1].plot(ep_arr, hist["val_acc"], color="tab:green")
    axes[1].axhline(teacher["merged_acc"] or 0.9358, color="red", ls="--",
                    label=f"teacher merged={teacher['merged_acc']:.4f}")
    axes[1].set_title("Val acc"); axes[1].legend(); axes[1].grid(True)
    axes[2].bar(ep_arr, hist["gap"],
                color=["tab:green" if g <= 0.05 else "tab:red" for g in hist["gap"]])
    axes[2].axhline(0.05, color="red", ls="--")
    axes[2].set_title("Gap"); axes[2].grid(True)
    plt.tight_layout(); plt.savefig(OUT_DIR / "training_curves.png", dpi=150); plt.close()

    def _plot_cm(cm, path, title):
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                        color="white" if cm[i,j] > cm.max()/2 else "black")
        plt.colorbar(im, ax=ax)
        plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

    _plot_cm(cm_base, OUT_DIR / "cm_base.png", f"Base acc={ms_base['acc']:.4f}")
    _plot_cm(cm_tta, OUT_DIR / "cm_tta16.png", f"TTA-16 acc={ms_tta['acc']:.4f}")

    print(f"\nAll outputs saved to: {OUT_DIR}")
    return {
        "base_acc": ms_base["acc"],
        "tta16_acc": ms_tta["acc"],
        "ci95": ci,
        "best_val_acc": best_val_acc,
    }


# ================================================================
# Main
# ================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--gamma", type=float, default=0.1)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()