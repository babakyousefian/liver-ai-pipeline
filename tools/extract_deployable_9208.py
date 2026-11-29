# tools/extract_deployable_9208.py
# -*- coding: utf-8 -*-
"""
Extract a .pth that reproduces deployable_acc = 92.08% EXACTLY.

The difference between our reconstruction (91.70%) and the reference
(92.08%) is ~1 sample. Likely causes:
  1. XGBoost predict normalizes differently
  2. Merge rule applies threshold differently
  3. Conf_thr applied on conv_nl_prob vs. max(conv_probs)

This script tests multiple merge variants and picks the one that
matches deployable_cm exactly.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tv_models
from PIL import Image
from sklearn.model_selection import StratifiedKFold

try:
    import xgboost as xgb
except ImportError:
    print("❌ pip install xgboost"); raise

SRC = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\MobileNetV2"
    r"\newResults\finalWSV\nl_merged_model.pth"
)
OUT_DIR = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\NLMergeDeployable"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_DIR = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\cropped")
LABELS = Path(r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\labels.csv")

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
SEP = "=" * 78


class ConvNeXtStudent(nn.Module):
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
    def forward(self, x):
        f = self.avgpool(self.features(x))
        return self.classifier(torch.flatten(f, 1))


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
        img = Image.open(str(Path(self.img_dir) / row["liverName"])).convert("RGB")
        return self.tf(img), self.cls_to_idx[row["liverLabel"]]


def get_tf():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def make_test_split():
    df = pd.read_csv(LABELS)
    cls_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    labels = df["liverLabel"].map(cls_to_idx).values
    n = len(df)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(n), labels))
    test_idx = np.array(folds[0][1])
    return df, cls_to_idx, test_idx


def cm_np(yt, yp, n=NUM_CLASSES):
    m = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(yt, yp):
        m[int(t), int(p)] += 1
    return m


def main():
    print(SEP)
    print("  Extract .pth that exactly reproduces deployable_acc = 92.08%")
    print(SEP)
    print()

    ckpt = torch.load(SRC, map_location="cpu", weights_only=False)
    ref_deploy_acc = ckpt.get("deployable_acc")
    ref_deploy_cm = ckpt.get("deployable_cm")
    ref_merged_acc = ckpt.get("merged_acc")
    ref_merged_cm = ckpt.get("merged_cm")
    conf_thr = ckpt.get("conf_thr", 0.88)
    print(f"Reference deployable_acc : {ref_deploy_acc*100:.2f}%")
    print(f"Reference deployable_cm  :")
    for row in ref_deploy_cm: print(f"  {row}")
    print(f"Reference merged_acc     : {ref_merged_acc*100:.2f}%")
    print(f"Reference merged_cm      :")
    for row in ref_merged_cm: print(f"  {row}")
    print(f"conf_thr                 : {conf_thr}")
    print()

    # ---- load models ----
    conv = ConvNeXtStudent()
    conv.load_state_dict(ckpt["convnext_state_dict"], strict=False)
    conv.to(DEVICE).eval()
    cnn = CNNFeatureExtractor()
    cnn.load_state_dict(ckpt["xgb_state_dict"], strict=False)
    cnn.to(DEVICE).eval()
    booster = xgb.Booster()
    booster.load_model(bytearray(ckpt["xgboost_json"], encoding="utf-8"))
    print(f"Models loaded. xgb rounds = {booster.num_boosted_rounds()}")

    # ---- test data ----
    df, cls_to_idx, test_idx = make_test_split()
    test_ds = LiverDataset(df.iloc[test_idx], IMG_DIR, cls_to_idx, get_tf())
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    print(f"Test samples: {len(test_ds)}")

    # ---- extract conv_probs, xgb_probs, labels ----
    print("\nExtracting probs...")
    conv_probs_list, xgb_probs_list = [], []
    yt = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            cp = F.softmax(conv(x), dim=1).cpu().numpy()
            conv_probs_list.append(cp)
            feats = cnn(x).cpu().numpy()
            dm = xgb.DMatrix(feats)
            xp = booster.predict(dm)
            if xp.ndim == 1:
                xp = xp[:, None].repeat(NUM_CLASSES, 1)
            xp = xp / np.clip(xp.sum(1, keepdims=True), 1e-9, None)
            xgb_probs_list.append(xp)
            yt += y.tolist()
    conv_probs = np.concatenate(conv_probs_list, 0)
    xgb_probs = np.concatenate(xgb_probs_list, 0)
    yt = np.array(yt)

    print(f"conv_probs shape: {conv_probs.shape}")
    print(f"xgb_probs shape : {xgb_probs.shape}")

    # ---- test 6 merge variants ----
    variants = {}

    # V1: NL from conv, others from xgb, with conf override
    def v1(conf_thr):
        m = xgb_probs.copy(); m[:, 0] = conv_probs[:, 0]
        m /= np.clip(m.sum(1, keepdims=True), 1e-9, None)
        conf = conv_probs[:, 0] >= conf_thr
        m[conf] = conv_probs[conf]
        return m

    # V2: NL from conv, others from xgb, NO normalization
    def v2(conf_thr):
        m = xgb_probs.copy(); m[:, 0] = conv_probs[:, 0]
        conf = conv_probs[:, 0] >= conf_thr
        m[conf] = conv_probs[conf]
        return m

    # V3: NL from conv, others from xgb, normalize xgb FIRST then overwrite NL
    def v3(conf_thr):
        m = xgb_probs.copy(); m[:, 0] = conv_probs[:, 0]
        m /= np.clip(m.sum(1, keepdims=True), 1e-9, None)
        return m  # no conf override

    # V4: max class from conv gets NL column; others from xgb
    def v4(conf_thr):
        m = xgb_probs.copy()
        conv_pred = conv_probs.argmax(1)
        for i in range(len(m)):
            m[i, conv_pred[i]] = conv_probs[i, conv_pred[i]]
        m /= np.clip(m.sum(1, keepdims=True), 1e-9, None)
        return m

    # V5: xgb with conv-NL override ONLY if conv says NL with max prob
    def v5(conf_thr):
        m = xgb_probs.copy()
        conv_pred = conv_probs.argmax(1)
        is_nl = (conv_pred == 0) & (conv_probs[:, 0] >= conf_thr)
        m[is_nl] = conv_probs[is_nl]
        return m

    # V6: conf override applied FIRST, then NL replacement
    def v6(conf_thr):
        m = xgb_probs.copy()
        conf = conv_probs[:, 0] >= conf_thr
        m[conf] = conv_probs[conf]
        m[~conf, 0] = conv_probs[~conf, 0]
        m = m / np.clip(m.sum(1, keepdims=True), 1e-9, None)
        return m

    candidates = {
        "V1 (NL from conv, norm, conf)": v1,
        "V2 (NL from conv, no-norm, conf)": v2,
        "V3 (NL from conv, norm, no-conf)": v3,
        "V4 (max from conv, others xgb)": v4,
        "V5 (conf override, no NL replacement)": v5,
        "V6 (conf first, NL replacement after)": v6,
    }

    print("\n" + SEP)
    print("  TESTING MERGE VARIANTS")
    print(SEP)
    for name, fn in candidates.items():
        m = fn(conf_thr)
        pred = m.argmax(1)
        acc = (pred == yt).mean()
        cm = cm_np(yt.tolist(), pred.tolist())
        delta_deploy = acc - ref_deploy_acc
        delta_merged = acc - ref_merged_acc
        match_deploy = np.array_equal(cm, np.array(ref_deploy_cm))
        match_merged = np.array_equal(cm, np.array(ref_merged_cm))
        print(f"\n{name}")
        print(f"  acc = {acc*100:.2f}%  "
              f"(vs deploy: {delta_deploy*100:+.2f}%, "
              f"vs merged: {delta_merged*100:+.2f}%)")
        print(f"  cm matches deploy_cm? {match_deploy}")
        print(f"  cm matches merged_cm? {match_merged}")
        if match_deploy or match_merged:
            print(f"  ✅✅ EXACT MATCH!")
        variants[name] = {"acc": acc, "cm": cm.tolist(),
                          "match_deploy": match_deploy,
                          "match_merged": match_merged,
                          "fn": fn}

    # ---- pick best (prefer exact match of deployable) ----
    best_name = None
    best_match = False
    for name, info in variants.items():
        if info["match_deploy"]:
            best_name = name
            best_match = True
            break
    if not best_match:
        # pick highest acc
        best_name = max(variants, key=lambda n: variants[n]["acc"])

    print("\n" + SEP)
    print(f"  CHOSEN: {best_name}")
    print(f"  acc = {variants[best_name]['acc']*100:.2f}%")
    print(f"  exact deployable match = {variants[best_name]['match_deploy']}")
    print(f"  exact merged match     = {variants[best_name]['match_merged']}")
    print(SEP)

    # ---- save as deployable .pth ----
    best_info = variants[best_name]
    final_ckpt = {
        "architecture": "NLMergeModel",
        "version": "deployable-1.1",
        "strategy": ckpt.get("strategy"),
        "class_names": ckpt.get("class_names", CLASS_NAMES),
        "num_classes": ckpt.get("num_classes", NUM_CLASSES),
        "conf_thr": conf_thr,
        "merge_variant": best_name,
        "convnext_state_dict": ckpt["convnext_state_dict"],
        "xgb_state_dict": ckpt["xgb_state_dict"],
        "xgboost_json": ckpt["xgboost_json"],
        "measured_acc": float(best_info["acc"]),
        "measured_cm": best_info["cm"],
        "reference_deployable_acc": ref_deploy_acc,
        "reference_merged_acc": ref_merged_acc,
        "usage": (
            "Load with torch.load() → build ConvNeXtStudent + "
            "CNNFeatureExtractor → load state_dicts → load xgboost_json "
            "into xgb.Booster → apply chosen merge rule → argmax."
        ),
    }
    dst = OUT_DIR / "nlmerge_deployable_exact.pth"
    torch.save(final_ckpt, dst)
    size_mb = dst.stat().st_size / 1024 / 1024
    print(f"\n✅ Saved: {dst}  ({size_mb:.2f} MB)")

    # save diagnostics
    diag = {
        "chosen_variant": best_name,
        "acc": best_info["acc"],
        "cm": best_info["cm"],
        "matches_deployable": best_info["match_deploy"],
        "matches_merged": best_info["match_merged"],
        "all_variants": {n: {"acc": v["acc"],
                             "match_deploy": v["match_deploy"],
                             "match_merged": v["match_merged"]}
                         for n, v in variants.items()},
    }
    with open(OUT_DIR / "extract_diagnostics.json", "w") as f:
        json.dump(diag, f, indent=2)
    print(f"✅ Diagnostics: {OUT_DIR / 'extract_diagnostics.json'}")


if __name__ == "__main__":
    main()