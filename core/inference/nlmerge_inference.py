# core/inference/nlmerge_inference.py
# -*- coding: utf-8 -*-
"""
NLMerge Inference — Ensemble (ConvNeXt + MobileNetV2 + XGBoost)
=================================================================
"""

from __future__ import annotations
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models as tv_models
from PIL import Image

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class _ConvNeXtBranch(nn.Module):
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


class _MobileNetV2Branch(nn.Module):
    def __init__(self):
        super().__init__()
        base = tv_models.mobilenet_v2(weights=None)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        f = self.avgpool(self.features(x))
        return torch.flatten(f, 1)


class NLMergeModel(nn.Module):
    def __init__(self, ckpt_path: str, device: str = DEFAULT_DEVICE):
        super().__init__()
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        if not HAS_XGB:
            raise RuntimeError("xgboost required: pip install xgboost")

        self.device_str = device
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.conf_thr = float(ckpt.get("conf_thr", 0.88))
        self.class_names = ckpt.get("class_names", CLASS_NAMES)
        self.ref_acc = float(ckpt.get("reference_deployable_acc", 0.9208))

        self.convnext = _ConvNeXtBranch(NUM_CLASSES)
        self.convnext.load_state_dict(ckpt["convnext_state_dict"], strict=False)

        self.cnn_feat = _MobileNetV2Branch()
        self.cnn_feat.load_state_dict(ckpt["xgb_state_dict"], strict=False)

        self.booster = xgb.Booster()
        self.booster.load_model(bytearray(ckpt["xgboost_json"], encoding="utf-8"))

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        print(f"✅ NLMergeModel loaded: conf_thr={self.conf_thr}, "
              f"ref_acc={self.ref_acc:.4f}, xgb_rounds={self.booster.num_boosted_rounds()}")

    def forward(self, x_tensor: torch.Tensor) -> torch.Tensor:
        """Forward pass. Gradient flows only through ConvNeXt (XGBoost has no grad)."""
        # ConvNeXt — gradient flows here
        conv_logits = self.convnext(x_tensor)
        conv_probs = F.softmax(conv_logits, dim=1)

        # XGBoost — no gradient (detach to avoid .numpy() error)
        feats = self.cnn_feat(x_tensor).detach().cpu().numpy()
        dm = xgb.DMatrix(feats)
        xgb_p = self.booster.predict(dm)
        if xgb_p.ndim == 1:
            xgb_p = np.tile(xgb_p[:, None], (1, NUM_CLASSES))
        xgb_p = xgb_p / np.clip(xgb_p.sum(1, keepdims=True), 1e-9, None)
        xgb_p_t = torch.tensor(xgb_p, device=x_tensor.device, dtype=torch.float32)

        # Merge rule V5 — use detached conv_probs for the "is_nl" mask
        # (the mask is a boolean decision, no gradient needed)
        conv_probs_np = conv_probs.detach().cpu().numpy()
        conv_pred = conv_probs_np.argmax(1)
        is_nl = (conv_pred == 0) & (conv_probs_np[:, 0] >= self.conf_thr)

        # Merged probs — gradient flows through conv_probs here
        merged = xgb_p_t.clone()
        merged[:, 0] = conv_probs[:, 0]  # ← gradient flows through this
        merged = merged / merged.sum(1, keepdim=True).clamp_min(1e-9)

        is_nl_t = torch.tensor(is_nl, device=x_tensor.device, dtype=torch.bool)
        merged[is_nl_t] = conv_probs[is_nl_t]  # ← and through this
        return merged

    @torch.no_grad()
    def predict(self, pil_image: Image.Image):
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        x = self.transform(pil_image).unsqueeze(0).to(self.device)
        probs = self.forward(x)[0].cpu().numpy()
        return int(probs.argmax()), probs

    @property
    def device(self):
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device(self.device_str)