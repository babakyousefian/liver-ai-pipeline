# tools/quick_inspect.py
# -*- coding: utf-8 -*-
"""
Quick Inspector — what is this .pth and what's its test accuracy?
"""
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tv_models
from PIL import Image
from sklearn.model_selection import StratifiedKFold

CKPT = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\MobileNetV2"
    r"\newResults\finalWSV\nl_merged_model.pth"
)
IMG_DIR = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\cropped")
LABELS = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\labels.csv")
CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

SEP = "=" * 78


# --------- architectures ---------
class MobileNetV2KDStudent(nn.Module):
    """Custom 3-stage head — used in KD pipeline."""
    def __init__(self, num_classes=4, dropout=0.2):
        super().__init__()
        base = tv_models.mobilenet_v2(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(1280, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        f = self.avgpool(self.features(x))
        return self.classifier(torch.flatten(f, 1))


class PlainMobileNetV2(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.net = tv_models.mobilenet_v2(weights=None, num_classes=num_classes)
    def forward(self, x): return self.net(x)


def main():
    print(SEP)
    print("  QUICK INSPECTOR — what is nl_merged_model.pth?")
    print(SEP)
    print()

    if not CKPT.exists():
        print(f"NOT FOUND: {CKPT}")
        return

    print(f"File  : {CKPT}")
    print(f"Size  : {CKPT.stat().st_size / 1024 / 1024:.2f} MB")
    print()

    # --------- load ---------
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    print(f"Top-level type: {type(ckpt).__name__}")

    if isinstance(ckpt, dict):
        print(f"Top-level keys: {list(ckpt.keys())}")
        print()
        print("--- Metadata (non-tensor) ---")
        for k, v in ckpt.items():
            if hasattr(v, "shape") and hasattr(v, "dtype"):
                continue
            s = str(v)
            if len(s) > 300:
                s = s[:300] + " ..."
            print(f"  {k}: {s}")
        print()

    # --------- extract state_dict ---------
    sd = None
    source = None
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "ema", "weights"):
            if key in ckpt and isinstance(ckpt[key], dict):
                sd = ckpt[key]; source = key; break
    if sd is None and isinstance(ckpt, dict) and all(
            hasattr(v, "shape") for v in ckpt.values()):
        sd = ckpt; source = "<top-level>"

    if sd is None:
        print("ERROR: cannot find state_dict")
        return

    print(f"state_dict source: '{source}'")
    print(f"Tensors: {len(sd)}")
    print(f"Total params: {sum(t.numel() for t in sd.values()):,}")
    print()

    keys = list(sd.keys())
    print("--- First 15 keys ---")
    for k in keys[:15]:
        print(f"  {k:55s} {tuple(sd[k].shape)}")
    print()
    print("--- Last 15 keys ---")
    for k in keys[-15:]:
        print(f"  {k:55s} {tuple(sd[k].shape)}")
    print()

    # --------- which arch? ---------
    print("--- Architecture test ---")
    arch_name = None
    model = None

    # candidate 1: custom KD student
    try:
        m = MobileNetV2KDStudent(4)
        r = m.load_state_dict(sd, strict=False)
        miss = [x for x in r.missing_keys if "num_batches_tracked" not in x]
        if not miss and not r.unexpected_keys:
            arch_name = "MobileNetV2KDStudent (custom 3-stage head)"
            model = m
            print(f"  ✅ EXACT match: {arch_name}")
        else:
            print(f"  ✗ KDStudent: missing={len(miss)} unexpected={len(r.unexpected_keys)}")
            if miss[:3]: print(f"      miss[:3]={miss[:3]}")
            if r.unexpected_keys[:3]: print(f"      unexp[:3]={r.unexpected_keys[:3]}")
    except Exception as e:
        print(f"  ✗ KDStudent: FAILED — {str(e)[:100]}")

    # candidate 2: plain mobilenet v2
    if arch_name is None:
        try:
            m = PlainMobileNetV2(4)
            r = m.load_state_dict(sd, strict=False)
            miss = [x for x in r.missing_keys if "num_batches_tracked" not in x]
            if not miss and not r.unexpected_keys:
                arch_name = "torchvision MobileNetV2 (plain, 4 classes)"
                model = m
                print(f"  ✅ EXACT match: {arch_name}")
            else:
                print(f"  ✗ Plain MV2: missing={len(miss)} unexpected={len(r.unexpected_keys)}")
        except Exception as e:
            print(f"  ✗ Plain MV2: FAILED — {str(e)[:100]}")

    if arch_name is None:
        print("\n  ⚠️ No exact match. Using KDStudent as best guess.")
        arch_name = "MobileNetV2KDStudent (BEST GUESS — keys did not match exactly)"
        model = MobileNetV2KDStudent(4)
        model.load_state_dict(sd, strict=False)

    model.to(DEVICE).eval()

    with torch.no_grad():
        out = model(torch.randn(1, 3, 224, 224, device=DEVICE))
    print(f"\n  Dummy forward (1,3,224,224) → {tuple(out.shape)}")
    print(f"  ARCHITECTURE: {arch_name}")
    print()

    # --------- eval on test split ---------
    print(SEP)
    print("  TEST EVALUATION (same 80/10/10 split, seed=42)")
    print(SEP)

    df = pd.read_csv(LABELS)
    cls_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    labels = df["liverLabel"].map(cls_to_idx).values
    n = len(df)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(n), labels))
    test_idx = np.array(folds[0][1])
    print(f"total={n}, test={len(test_idx)}")

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    class DS(Dataset):
        def __init__(self, idx): self.idx = idx
        def __len__(self): return len(self.idx)
        def __getitem__(self, i):
            row = df.iloc[self.idx[i]]
            img = Image.open(os.path.join(IMG_DIR, row["liverName"])).convert("RGB")
            return tf(img), cls_to_idx[row["liverLabel"]]

    test_loader = DataLoader(DS(test_idx), batch_size=32, shuffle=False, num_workers=0)

    # base
    yt, yp = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            lg = model(x)
            if isinstance(lg, tuple): lg = lg[0]
            yp += lg.argmax(1).cpu().tolist()
            yt += y.tolist()

    correct = sum(t == p for t, p in zip(yt, yp))
    acc = correct / len(yt)
    print(f"\n  Base test accuracy: {acc*100:.2f}%  ({correct}/{len(yt)})")

    # confusion
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(yt, yp):
        cm[t, p] += 1
    print(f"\n  Confusion matrix:\n{cm}")
    print(f"\n  Per-class recall:")
    for i, c in enumerate(CLASS_NAMES):
        rec = cm[i, i] / max(1, cm[i].sum())
        print(f"    {c}: {rec*100:.1f}%")

    print()
    print(SEP)
    print("  SUMMARY")
    print(SEP)
    print(f"  Architecture : {arch_name}")
    print(f"  Params       : {sum(t.numel() for t in sd.values()):,}")
    print(f"  Test accuracy: {acc*100:.2f}%")
    print()
    print("  Reference:")
    print("    • KD best (mobilenetv2_kd_best.pth): ~90.2%")
    print("    • Concat (row-picked):                ~93.6%")
    print()


if __name__ == "__main__":
    main()