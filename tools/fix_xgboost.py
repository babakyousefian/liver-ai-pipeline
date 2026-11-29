# tools/fix_xgboost.py
# -*- coding: utf-8 -*-
"""
Phase B: Diagnose and (if possible) recover the FULL XGBoost model
from nl_merged_model.pth.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tv_models
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

SRC = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\MobileNetV2"
    r"\newResults\finalWSV\nl_merged_model.pth"
)
IMG_DIR = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\cropped")
LABELS = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\labels.csv")
OUT = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\bestModels\bestKDEnsembles\NLMergeDeployable")
OUT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["NL","G1","G2","G3"]
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

SEP = "=" * 78


class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        base = tv_models.mobilenet_v2(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        f = self.avgpool(self.features(x))
        return torch.flatten(f, 1)


class LiverDataset(Dataset):
    def __init__(self, df, img_dir, cls_to_idx, tf):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.cls_to_idx = cls_to_idx
        self.tf = tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row if False else __import__("os").path.join(self.img_dir, row["liverName"])).convert("RGB")
        return self.tf(img), self.cls_to_idx[row["liverLabel"]]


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
    n_val = max(1, int(len(remaining) * (0.10/0.90)))
    val_idx = remaining[:n_val]
    train_idx = remaining[n_val:]
    return df, cls_to_idx, train_idx, val_idx, test_idx


def main():
    print(SEP); print("  PHASE B: XGBoost diagnosis"); print(SEP)
    ckpt = torch.load(SRC, map_location="cpu", weights_only=False)

    # ---- inspect xgboost_json ----
    xgb_json = ckpt["xgboost_json"]
    print(f"xgboost_json length: {len(xgb_json):,} chars")

    # Parse JSON to inspect structure
    try:
        xgb_dict = json.loads(xgb_json)
        learner = xgb_dict.get("learner", {})
        gbtree = learner.get("gradient_booster", {}).get("model", {})
        params = gbtree.get("gbtree_model_param", {})
        num_trees = params.get("num_trees", "?")
        iteration_indptr = gbtree.get("iteration_indptr", [])
        print(f"num_trees in JSON    : {num_trees}")
        print(f"iteration_indptr len : {len(iteration_indptr)}")
        if len(iteration_indptr) > 0:
            print(f"iteration_indptr[-1]: {iteration_indptr[-1]}")
        trees = gbtree.get("trees", [])
        print(f"trees array length   : {len(trees)}")
    except Exception as e:
        print(f"JSON parse failed: {e}")

    # ---- load as booster ----
    print("\nLoading as xgb.Booster...")
    booster = xgb.Booster()
    booster.load_model(bytearray(xgb_json, encoding="utf-8"))
    n_rounds = booster.num_boosted_rounds()
    print(f"num_boosted_rounds() : {n_rounds}")
    print(f"num_features()       : {booster.num_features()}")
    print(f"num_classes via attr :", booster.attributes())

    # ---- test prediction ----
    print("\nTesting XGBoost prediction on 4 random features...")
    dummy = np.random.randn(4, 1280).astype(np.float32)
    dm = xgb.DMatrix(dummy)
    try:
        pred = booster.predict(dm)
        print(f"pred shape: {pred.shape}")
        print(f"pred[:4] : {pred[:4]}")
        if pred.ndim == 2 and pred.shape[1] == NUM_CLASSES:
            print("✅ Multi-class (4 outputs) — GOOD")
        elif pred.ndim == 1:
            print("⚠️ Single output — this is a REGRESSOR or single-class, NOT 4-class classifier")
    except Exception as e:
        print(f"predict failed: {e}")

    # ---- evaluate on test set with real features ----
    print(SEP); print("  Testing XGBoost on actual test data"); print(SEP)
    df, cls_to_idx, train_idx, val_idx, test_idx = make_split()
    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    cnn = CNNFeatureExtractor()
    sd = ckpt["xgb_state_dict"]
    sd = {k.replace("module.",""): v for k,v in sd.items()}
    cnn.load_state_dict(sd, strict=False)
    cnn.to(DEVICE).eval()

    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, tf)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    all_feats = []
    all_y = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            feats = cnn(x).cpu().numpy()
            all_feats.append(feats)
            all_y.extend(y.tolist())
    all_feats = np.concatenate(all_feats, 0)
    all_y = np.array(all_y)
    print(f"Features shape: {all_feats.shape}, labels: {all_y.shape}")

    dm = xgb.DMatrix(all_feats)
    preds = booster.predict(dm)
    print(f"Predictions shape: {preds.shape}")
    print(f"preds[:3]:\n{preds[:3]}")

    # interpret predictions
    if preds.ndim == 2 and preds.shape[1] == NUM_CLASSES:
        pred_labels = preds.argmax(1)
        acc = (pred_labels == all_y).mean()
        print(f"\n✅ XGBoost test accuracy (argmax of 4 probs): {acc*100:.2f}%")
        cm = np.zeros((4,4), dtype=int)
        for t,p in zip(all_y, pred_labels):
            cm[t,p] += 1
        print(f"Confusion matrix:\n{cm}")
    elif preds.ndim == 1 and len(np.unique(preds)) <= NUM_CLASSES:
        pred_labels = preds.astype(int)
        acc = (pred_labels == all_y).mean()
        print(f"\nXGBoost test accuracy (single output as label): {acc*100:.2f}%")
    else:
        print(f"\n⚠️ Cannot interpret predictions — shape {preds.shape}")

    # ---- recommendation ----
    print(SEP); print("  RECOMMENDATION"); print(SEP)
    if preds.ndim == 2 and preds.shape[1] == NUM_CLASSES:
        acc = (preds.argmax(1) == all_y).mean()
        if acc >= 0.85:
            print(f"✅ XGBoost is VALID (acc={acc*100:.2f}%). Use it in the merge rule.")
            print(f"   → Proceed with Phase C (package as deployable .pth)")
            print(f"   → Then Phase D (fine-tune the packaged .pth)")
        else:
            print(f"⚠️ XGBoost is WEAK (acc={acc*100:.2f}%). Merge rule will hurt.")
            print(f"   → Consider replacing XGBoost with a fresh lightweight classifier")
    else:
        print(f"❌ XGBoost is NOT a 4-class classifier. Cannot use it directly.")
        print(f"   → We need to TRAIN a fresh 4-class XGBoost on features.")
        print(f"   → See Phase C below.")


if __name__ == "__main__":
    main()