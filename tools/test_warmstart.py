# tools/test_warmstart.py
import torch
import torch.nn as nn
from torchvision import models as tv_models
from pathlib import Path

CLASS_NAMES = ["NL", "G1", "G2", "G3"]
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

STUDENT_CKPT = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\selfSupervisedLearning\final_models\final_model.pth"
)

class ResNet50Student(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.net = tv_models.resnet50(weights=None, num_classes=num_classes)
    def forward(self, x):
        return self.net(x)

ck = torch.load(str(STUDENT_CKPT), map_location="cpu", weights_only=False)
state = ck["model_state_dict"]

model = ResNet50Student(NUM_CLASSES)
missing, unexpected = model.load_state_dict(state, strict=False)
print(f"missing: {len(missing)}")
print(f"unexpected: {len(unexpected)}")
if missing[:5]: print(f"  first missing: {missing[:5]}")
if unexpected[:5]: print(f"unexpected: {unexpected[:5]}")

model.to(DEVICE).eval()
# Test forward
x = torch.randn(4, 3, 224, 224).to(DEVICE)
with torch.no_grad():
    out = model(x)
print(f"forward output shape: {out.shape}")
print(f"output: {out.cpu().numpy()}")
