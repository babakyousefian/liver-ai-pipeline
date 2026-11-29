# tools/inpector_convNeXt.py
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from torchvision import models as tv_models

NUM_CLASSES = 4
CKPT = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\bestKDEnsemble\bestKDE.pth"
)


class ConvNeXtKDTeacher(nn.Module):
    """
    Matches bestKDE.pth EXACTLY.

    Checkpoint keys and what they map to:
        classifier.0.weight    (768,)      -> LayerNorm(768) at classifier[0]
        classifier.2.1.weight  (256, 768)  -> Linear(768,256) at classifier[2][1]
        classifier.2.2.weight  (256,)      -> BatchNorm1d(256) at classifier[2][2]
        classifier.2.5.weight  (4, 256)    -> Linear(256,4) at classifier[2][5]

    We place Identity() at indices that must be "empty" (0, and 3/4 in inner
    Sequential) so that the parameter-bearing layers land on the EXACT
    indices the checkpoint uses.
    """
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        base = tv_models.convnext_tiny(weights=None)
        self.features = base.features
        self.avgpool  = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.LayerNorm(768),               # classifier.0  ✅
            nn.Identity(),                   # classifier.1  (no params)
            nn.Sequential(                   # classifier.2
                nn.Identity(),               #   classifier.2.0  (no params)
                nn.Linear(768, 256),         #   classifier.2.1  ✅
                nn.BatchNorm1d(256),         #   classifier.2.2  ✅
                nn.GELU(),                   #   classifier.2.3  (no params)
                nn.Dropout(0.3),             #   classifier.2.4  (no params)
                nn.Linear(256, num_classes), #   classifier.2.5  ✅
            ),
        )

    def forward(self, x, return_features: bool = False):
        f = self.features(x)
        f = self.avgpool(f)
        flat = torch.flatten(f, 1)
        logits = self.classifier(flat)
        if return_features:
            return logits, flat
        return logits


def main():
    print("Loading checkpoint:", CKPT)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    print("\nActual classifier keys in checkpoint:")
    for k, v in sd.items():
        if k.startswith("classifier"):
            print(f"  {k:35s} shape={tuple(v.shape)}")

    print("\nBuilding model ...")
    m = ConvNeXtKDTeacher(num_classes=NUM_CLASSES)

    print("\nModel's classifier keys:")
    for k, v in m.state_dict().items():
        if k.startswith("classifier"):
            print(f"  {k:35s} shape={tuple(v.shape)}")

    print("\nLoading state_dict ...")
    r = m.load_state_dict(sd, strict=False)
    print(f"  missing   : {r.missing_keys}")
    print(f"  unexpected: {r.unexpected_keys}")

    if not r.missing_keys and not r.unexpected_keys:
        print("\n[OK] EXACT match — no missing/unexpected keys.")
    else:
        print("\n[WARN] Some keys mismatched — see lists above.")

    m.eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, 224, 224))
    print(f"\nForward test -> output shape = {tuple(out.shape)}")

    if out.shape == (1, NUM_CLASSES):
        print("[OK] Forward works. You can now run option 13 from main menu.")
    else:
        print("[FAIL] Unexpected output shape.")


if __name__ == "__main__":
    main()