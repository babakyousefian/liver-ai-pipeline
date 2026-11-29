# check_ssl_deps.py
import importlib

packages = {
    "torch": "PyTorch",
    "torchvision": "TorchVision",
    "sklearn": "scikit-learn",
    "numpy": "NumPy",
    "pandas": "Pandas",
    "matplotlib": "Matplotlib",
    "seaborn": "Seaborn",
    "cv2": "OpenCV",
    "albumentations": "Albumentations",
    "PIL": "Pillow",
    "tqdm": "tqdm",
    "captum": "Captum (interpretability)",
    "lime": "LIME (interpretability)",
    "shap": "SHAP (interpretability)",
    "reportlab": "ReportLab (PDF)",
    "kornia": "Kornia (augmentation)",
    "optuna": "Optuna (HPO)",
    "tensorboard": "TensorBoard (logging)",
}

print("🔍 Checking dependencies...\n")

missing = []
optional_missing = []

core = ["torch", "torchvision", "sklearn", "numpy", "pandas", "matplotlib",
        "seaborn", "cv2", "albumentations", "PIL", "tqdm"]

for pkg_name, display_name in packages.items():
    try:
        mod = importlib.import_module(pkg_name)
        version = getattr(mod, "__version__", "?")
        print(f"✅ {display_name:<35} v{version}")
    except ImportError:
        print(f"❌ {display_name:<35} NOT INSTALLED")
        if pkg_name in core:
            missing.append((pkg_name, display_name))
        else:
            optional_missing.append((pkg_name, display_name))

print()
if missing:
    print("🚨 CRITICAL MISSING (training will fail):")
    for pkg, name in missing:
        print(f"   pip install {pkg}")
else:
    print("✅ All CRITICAL packages installed")

if optional_missing:
    print("\n⚠️ OPTIONAL MISSING (will skip features):")
    for pkg, name in optional_missing:
        print(f"   pip install {pkg}")
else:
    print("✅ All OPTIONAL packages installed")