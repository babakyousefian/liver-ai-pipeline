# tools/inspect_final_model.py
import torch

path = r"C:\Users\liana\Documents\pythonProjects\FinalTasks\finalReports\selfSupervisedLearning\final_models\final_model.pth"
ckpt = torch.load(path, map_location="cpu", weights_only=False)

print("Top-level keys:", list(ckpt.keys()))

# پیدا کردن state_dict
sd = None
if "model_state_dict" in ckpt:
    sd = ckpt["model_state_dict"]
elif "state_dict" in ckpt:
    sd = ckpt["state_dict"]
else:
    sd = ckpt # شاید خودش دیکشنری باشه

print(f"\nNumber of tensors: {len(sd)}")
print("\nFirst 10 keys and shapes:")
for i, (k, v) in enumerate(sd.items()):
    if i < 10:
        print(f"  {k:40s} | {tuple(v.shape)}")
    else:
        break

print("\nLast 10 keys and shapes:")
keys = list(sd.keys())
for k in keys[-10:]:
    print(f"  {k:40s} | {tuple(sd[k].shape)}")