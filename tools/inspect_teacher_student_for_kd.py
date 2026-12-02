# tools/inspect_teacher_student_for_kd.py
# -*- coding: utf-8 -*-
"""
Inspect final_model.pth (Student) and nlmerge_deployable_exact.pth (Teacher)
to determine exact architectures, parameter counts, and checkpoints structure.

Usage:
    python tools/inspect_teacher_student_for_kd.py
"""

from __future__ import annotations
import os, sys, json
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import numpy as np

try:
    from torchvision import models as tv_models

    HAS_TV = True
except ImportError:
    HAS_TV = False

try:
    import xgboost as xgb

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

SEP = "=" * 78
SUB = "-" * 78

STUDENT_CKPT = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\selfSupervisedLearning\final_models\final_model.pth"
)
TEACHER_CKPT = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsembles\NLMergeDeployable"
    r"\nlmerge_deployable_exact.pth"
)

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4


def _is_tensor(v):
    return hasattr(v, "shape") and hasattr(v, "dtype")


def _extract_state_dict(ckpt):
    """Extract state_dict from a checkpoint."""
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model", "net",
                    "ema", "ema_state_dict", "weights", "convnext_state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                if ckpt[key] and any(hasattr(v, "shape") for v in ckpt[key].values()):
                    return ckpt[key], key
        if ckpt and all(hasattr(v, "shape") for v in ckpt.values()):
            return ckpt, "<top-level>"
    return ckpt, None


def inspect_checkpoint(path: Path, label: str, verbose: bool = True):
    """Full checkpoint inspection."""
    print(SEP)
    print(f"  INSPECTING: {label}")
    print(SEP)
    print(f"  Path: {path}")

    if not path.exists():
        print(f"  ❌ FILE NOT FOUND")
        return None

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"  Size: {size_mb:.2f} MB")
    print()

    # load
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"  ❌ LOAD FAILED: {e}")
        return None

    print(f"  Top-level type: {type(ckpt).__name__}")
    if isinstance(ckpt, dict):
        print(f"  Top-level keys: {list(ckpt.keys())}")
    print()

    # metadata
    if isinstance(ckpt, dict):
        print(SUB)
        print("  METADATA (non-tensor keys)")
        print(SUB)
        for k, v in ckpt.items():
            if _is_tensor(v):
                continue
            s = str(v)
            if len(s) > 200:
                s = s[:200] + "..."
            print(f"  {k}: {s}")
        print()

    # find state_dict
    sd, source = _extract_state_dict(ckpt)
    if sd is None:
        print("  ❌ No state_dict found in checkpoint")
        return {"ckpt": ckpt, "sd": None}

    print(SUB)
    print(f"  STATE DICT (source: '{source}')")
    print(SUB)
    print(f"  Tensors: {len(sd)}")
    total_params = sum(int(v.numel()) for v in sd.values() if hasattr(v, "numel"))
    print(f"  Total params: {total_params:,}")
    print()

    keys = list(sd.keys())

    # first 20 keys
    print(SUB)
    print("  FIRST 20 KEYS")
    print(SUB)
    for k in keys[:20]:
        v = sd[k]
        print(f"  {k:60s} {tuple(v.shape)}")
    print()

    # last 20 keys (head)
    print(SUB)
    print("  LAST 20 KEYS (classifier/head)")
    print(SUB)
    for k in keys[-20:]:
        v = sd[k]
        print(f"  {k:60s} {tuple(v.shape)}")
    print()

    # top-level prefixes
    print(SUB)
    print("  TOP-LEVEL MODULE PREFIXES")
    print(SUB)
    prefixes = Counter(k.split(".")[0] for k in keys)
    for p, c in prefixes.most_common():
        print(f"  {p:30s} → {c} tensors")
    print()

    # 2-level breakdown
    print(SUB)
    print("  2-LEVEL MODULE BREAKDOWN")
    print(SUB)
    two_level = Counter()
    for k in keys:
        parts = k.split(".")
        two_level[".".join(parts[:2]) if len(parts) >= 2 else parts[0]] += 1
    for p, c in sorted(two_level.items()):
        print(f"  {p:35s} → {c} tensors")
    print()

    # classifier / head analysis
    print(SUB)
    print("  CLASSIFIER / HEAD ANALYSIS")
    print(SUB)
    head_keys = [k for k in keys if any(
        s in k.lower() for s in ("classifier", "fc", "head", "logits", "final"))]
    if head_keys:
        for k in head_keys:
            v = sd[k]
            print(f"  {k:60s} {tuple(v.shape)}")
    else:
        print("  (no obvious classifier keys found)")
    print()

    return {
        "ckpt": ckpt,
        "sd": sd,
        "source": source,
        "num_tensors": len(sd),
        "total_params": total_params,
        "keys": keys,
        "size_mb": size_mb,
    }


def try_reconstruct_student(info: dict):
    """
    Try to reconstruct the student architecture by testing known architectures.
    """
    sd = info["sd"]
    if sd is None:
        return

    print(SEP)
    print("  STUDENT ARCHITECTURE RECONSTRUCTION")
    print(SEP)

    if not HAS_TV:
        print("  ⚠️ torchvision not available")
        return

    candidates = []

    # --- ResNet50 ---
    try:
        m = tv_models.resnet50(weights=None, num_classes=NUM_CLASSES)
        r = m.load_state_dict(sd, strict=False)
        missing = [k for k in r.missing_keys if "num_batches_tracked" not in k]
        unexpected = r.unexpected_keys
        candidates.append({
            "name": "torchvision ResNet50 (num_classes=4)",
            "missing": len(missing),
            "unexpected": len(unexpected),
            "exact": len(missing) == 0 and len(unexpected) == 0,
            "missing_sample": missing[:3],
            "unexpected_sample": unexpected[:3],
        })
    except Exception as e:
        candidates.append({"name": "ResNet50", "error": str(e)[:100]})

    # --- ResNet50 with fc.1 (dropout wrapper) ---
    try:
        m = tv_models.resnet50(weights=None, num_classes=NUM_CLASSES)
        in_f = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(0.15), nn.Linear(in_f, NUM_CLASSES))
        # remap keys: fc.weight -> fc.1.weight, fc.bias -> fc.1.bias
        remapped = {}
        for k, v in sd.items():
            if k == "fc.weight":
                remapped["fc.1.weight"] = v
            elif k == "fc.bias":
                remapped["fc.1.bias"] = v
            else:
                remapped[k] = v
        r = m.load_state_dict(remapped, strict=False)
        missing = [k for k in r.missing_keys if "num_batches_tracked" not in k]
        unexpected = r.unexpected_keys
        candidates.append({
            "name": "ResNet50 + Dropout(0.15)+Linear wrapper",
            "missing": len(missing),
            "unexpected": len(unexpected),
            "exact": len(missing) == 0 and len(unexpected) == 0,
            "missing_sample": missing[:3],
            "unexpected_sample": unexpected[:3],
        })
    except Exception as e:
        candidates.append({"name": "ResNet50+dropout", "error": str(e)[:100]})

    # --- ResNet18 ---
    try:
        m = tv_models.resnet18(weights=None, num_classes=NUM_CLASSES)
        r = m.load_state_dict(sd, strict=False)
        missing = [k for k in r.missing_keys if "num_batches_tracked" not in k]
        candidates.append({
            "name": "torchvision ResNet18 (num_classes=4)",
            "missing": len(missing),
            "unexpected": len(r.unexpected_keys),
            "exact": len(missing) == 0 and len(r.unexpected_keys) == 0,
        })
    except Exception as e:
        pass

    # --- ConvNeXt-Tiny ---
    try:
        m = tv_models.convnext_tiny(weights=None, num_classes=NUM_CLASSES)
        r = m.load_state_dict(sd, strict=False)
        missing = [k for k in r.missing_keys if "num_batches_tracked" not in k]
        candidates.append({
            "name": "torchvision ConvNeXt-Tiny (num_classes=4)",
            "missing": len(missing),
            "unexpected": len(r.unexpected_keys),
            "exact": len(missing) == 0 and len(r.unexpected_keys) == 0,
        })
    except Exception as e:
        pass

    # --- MobileNetV2 ---
    try:
        m = tv_models.mobilenet_v2(weights=None, num_classes=NUM_CLASSES)
        r = m.load_state_dict(sd, strict=False)
        missing = [k for k in r.missing_keys if "num_batches_tracked" not in k]
        candidates.append({
            "name": "torchvision MobileNetV2 (num_classes=4)",
            "missing": len(missing),
            "unexpected": len(r.unexpected_keys),
            "exact": len(missing) == 0 and len(r.unexpected_keys) == 0,
        })
    except Exception as e:
        pass

    print()
    for c in candidates:
        if "error" in c:
            print(f"  {c['name']:45s} FAILED: {c['error']}")
        else:
            status = "✅ EXACT" if c["exact"] else "⚠️"
            print(f"  {c['name']:45s} missing={c['missing']:3d} unexpected={c['unexpected']:3d} {status}")
            if not c["exact"] and c.get("missing_sample"):
                print(f"      missing[:3]: {c['missing_sample']}")
            if not c["exact"] and c.get("unexpected_sample"):
                print(f"      unexpected[:3]: {c['unexpected_sample']}")
    print()


def inspect_teacher(info: dict):
    """Inspect the teacher (nlmerge ensemble)."""
    ckpt = info["ckpt"]
    if not isinstance(ckpt, dict):
        return

    print(SEP)
    print("  TEACHER (NLMergeModel) COMPONENT ANALYSIS")
    print(SEP)

    print(f"  Strategy: {ckpt.get('strategy')}")
    print(f"  Merge variant: {ckpt.get('merge_variant')}")
    print(f"  conf_thr: {ckpt.get('conf_thr')}")
    print(f"  class_names: {ckpt.get('class_names')}")
    print(f"  num_classes: {ckpt.get('num_classes')}")
    print()

    # convnext part
    if "convnext_state_dict" in ckpt:
        sd_conv = ckpt["convnext_state_dict"]
        n_conv = len(sd_conv)
        p_conv = sum(v.numel() for v in sd_conv.values())
        print(f"  convnext_state_dict: {n_conv} tensors, {p_conv:,} params")
        # check if it's convnext_tiny
        if HAS_TV:
            try:
                from torchvision import models as tv_models
                m = tv_models.convnext_tiny(weights=None, num_classes=NUM_CLASSES)
                # we need custom head, but just check base features
                conv_sd = {k: v for k, v in sd_conv.items() if not k.startswith("classifier")}
                missing = [k for k in m.state_dict() if not k.startswith("classifier") and k not in conv_sd]
                print(f"    features match convnext_tiny: {len(missing) == 0}")
            except Exception as e:
                print(f"    reconstruction check failed: {e}")
    print()

    # xgb_state_dict (CNN feature extractor)
    if "xgb_state_dict" in ckpt:
        sd_xgb = ckpt["xgb_state_dict"]
        n_xgb = len(sd_xgb)
        p_xgb = sum(v.numel() for v in sd_xgb.values())
        print(f"  xgb_state_dict: {n_xgb} tensors, {p_xgb:,} params")
        # check if it's mobilenet_v2
        if HAS_TV:
            try:
                m = tv_models.mobilenet_v2(weights=None)
                feats_sd = {k: v for k, v in sd_xgb.items() if k.startswith("features")}
                missing = [k for k in m.state_dict() if k.startswith("features") and k not in feats_sd]
                print(f"    features match mobilenet_v2: {len(missing) == 0}")
            except Exception as e:
                print(f"    reconstruction check failed: {e}")
    print()

    # xgboost
    if "xgboost_json" in ckpt:
        if HAS_XGB:
            try:
                booster = xgb.Booster()
                booster.load_model(bytearray(ckpt["xgboost_json"], encoding="utf-8"))
                print(f"  XGBoost booster loaded:")
                print(f"    num_boosted_rounds: {booster.num_boosted_rounds()}")
                print(f"    num_features: {booster.num_features()}")
            except Exception as e:
                print(f"  XGBoost load failed: {e}")
        else:
            print(f"  ⚠️ xgboost not installed")
    print()

    # reference metrics
    print(SUB)
    print("  REFERENCE METRICS (from teacher metadata)")
    print(SUB)
    for k in ("merged_acc", "merged_f1", "deployable_acc", "deployable_f1"):
        if k in ckpt:
            print(f"  {k}: {ckpt[k]}")
    if "merged_cm" in ckpt:
        print(f"  merged_cm:")
        for row in ckpt["merged_cm"]:
            print(f"    {row}")
    if "deployable_cm" in ckpt:
        print(f"  deployable_cm:")
        for row in ckpt["deployable_cm"]:
            print(f"    {row}")
    print()


def main():
    print(SEP)
    print("  INSPECT TEACHER / STUDENT FOR KD ENSEMBLE")
    print(SEP)
    print()

    # ============================================================
    # STUDENT
    # ============================================================
    student_info = inspect_checkpoint(STUDENT_CKPT, "STUDENT (final_model.pth)")
    if student_info:
        try_reconstruct_student(student_info)

    print()
    print()
    print()

    # ============================================================
    # TEACHER
    # ============================================================
    teacher_info = inspect_checkpoint(TEACHER_CKPT, "TEACHER (nlmerge_deployable_exact.pth)")
    if teacher_info:
        inspect_teacher(teacher_info)

    print(SEP)
    print("  DONE")
    print(SEP)
    print()
    print("  Please copy-paste this entire output back to chat.")
    print("  Then I'll write the KD ensemble code with all the details")
    print("  (per-class weighted loss for NL+G2, 3 seeds, CV5, CI95, TTA, PDF).")


if __name__ == "__main__":
    main()