
# -*- mode: python ; coding: utf-8 -*-

import os
import sys
import sysconfig

from PyInstaller.utils.hooks import collect_all, collect_submodules

# ================================================================
# PATHS
# ================================================================

PROJECT_ROOT = os.path.abspath(os.path.dirname(SPEC))
SITE_PACKAGES = sysconfig.get_paths()["purelib"]

datas = []
binaries = []
hiddenimports = []

print("=" * 65)
print(" LiverAI | PyInstaller configuration")
print("=" * 65)
print(f"Project: {PROJECT_ROOT}")
print(f"Python:  {sys.executable}")
print(f"Packages: {SITE_PACKAGES}")


# ================================================================
# HELPERS
# ================================================================

def project_path(relative_path):
    return os.path.join(PROJECT_ROOT, relative_path)


def add_file(relative_path, destination=None, required=False):
    source = project_path(relative_path)

    if not os.path.isfile(source):
        message = f"File not found: {relative_path}"

        if required:
            raise FileNotFoundError(message)

        print(f"WARNING: {message}")
        return

    if destination is None:
        destination = os.path.dirname(relative_path).replace("\\", "/")

    datas.append((source, destination))
    print(f"DATA: {relative_path}")


def add_folder(relative_path, destination=None, required=False):
    source_folder = project_path(relative_path)

    if not os.path.isdir(source_folder):
        message = f"Folder not found: {relative_path}"

        if required:
            raise FileNotFoundError(message)

        print(f"WARNING: {message}")
        return

    if destination is None:
        destination = relative_path.replace("\\", "/")

    count = 0

    for root, dirs, files in os.walk(source_folder):
        dirs[:] = [
            d for d in dirs
            if d not in ("__pycache__", ".git", ".venv")
        ]

        relative_dir = os.path.relpath(root, source_folder)

        if relative_dir == ".":
            target_dir = destination
        else:
            target_dir = os.path.join(destination, relative_dir)

        target_dir = target_dir.replace("\\", "/")

        for filename in files:
            source_file = os.path.join(root, filename)
            datas.append((source_file, target_dir))
            count += 1

    print(f"FOLDER: {relative_path} ({count} files)")



def collect_package(package_name):
    """
    Collect package data, binaries and hidden imports.
    Exclude optional testing modules from XGBoost.
    """

    global datas, binaries, hiddenimports

    print(f"\nCollecting package: {package_name}")

    try:
        if package_name == "xgboost":

            package_datas, package_binaries, package_hidden = (
                collect_all(
                    "xgboost",
                    filter_submodules=lambda name: (
                        not name.startswith("xgboost.testing")
                    )
                )
            )

        else:
            package_datas, package_binaries, package_hidden = (
                collect_all(package_name)
            )

        datas += package_datas
        binaries += package_binaries
        hiddenimports += package_hidden

        print(
            f"  Data: {len(package_datas)} | "
            f"Binaries: {len(package_binaries)} | "
            f"Hidden imports: {len(package_hidden)}"
        )

    except Exception as exc:
        raise RuntimeError(
            f"Could not collect required package "
            f"'{package_name}': {exc}"
        ) from exc



def collect_project_modules(package_name):
    """
    Collect dynamically imported Python modules
    from project packages.
    """

    global hiddenimports

    package_dir = project_path(package_name)

    if not os.path.isdir(package_dir):
        print(f"WARNING: Project package not found: {package_name}")
        return

    try:
        modules = collect_submodules(package_name)
        hiddenimports.extend(modules)

        print(
            f"PROJECT MODULES: {package_name} "
            f"({len(modules)} modules)"
        )

    except Exception as exc:
        print(
            f"WARNING: Could not collect {package_name}: {exc}"
        )


# ================================================================
# PYTHON PACKAGES
# ================================================================

# PyTorch
collect_package("torch")

# TorchVision
# IMPORTANT: torchvision must NOT appear in excludes.
collect_package("torchvision")

# XGBoost
collect_package("xgboost")


# ================================================================
# PROJECT DATA FILES
# ================================================================

# Application assets
add_file("assets/favicon.ico", "assets", required=True)
add_file("assets/logo.png", "assets", required=False)

add_folder(
    "assets/sounds",
    "assets/sounds",
    required=False
)

add_folder(
    "assets/fonts",
    "assets/fonts",
    required=False
)

add_folder(
    "packages/facilities/assets/musics",
    "packages/facilities/assets/musics",
    required=False
)


# ================================================================
# AI MODEL FILES
# ================================================================

add_file(
    "finalReports/bestModels/bestKDEnsembles/"
    "NLMergeDeployable/nlmerge_deployable_exact.pth",

    "finalReports/bestModels/bestKDEnsembles/NLMergeDeployable",

    required=True
)

add_file(
    "finalReports/labels.csv",
    "finalReports",
    required=False
)

add_file(
    "core/security/models/liver_model.pkl",
    "core/security/models",
    required=False
)


# ================================================================
# USER DATA AND SETTINGS
# ================================================================

add_file("users_db.json", ".", required=False)

for filename in [
    "settings.json",
    "stats.json",
    "smart_suggestions.json",
    "onboarding.json",
]:
    add_file(filename, ".", required=False)


# ================================================================
# PROJECT PYTHON MODULES
# ================================================================

# These are collected as Python modules, not as data files.
collect_project_modules("core")
collect_project_modules("gui")
collect_project_modules("src")


# ================================================================
# ADDITIONAL HIDDEN IMPORTS
# ================================================================

hiddenimports += [

    # ------------------------------------------------------------
    # PyQt5
    # ------------------------------------------------------------

    "PyQt5",
    "PyQt5.QtCore",
    "PyQt5.QtGui",
    "PyQt5.QtWidgets",
    "PyQt5.QtSvg",
    "PyQt5.QtPrintSupport",
    "PyQt5.QtNetwork",

    # ------------------------------------------------------------
    # Image processing
    # ------------------------------------------------------------

    "cv2",
    "numpy",
    "PIL",
    "PIL.Image",
    "PIL.ImageOps",
    "PIL.ImageEnhance",

    # ------------------------------------------------------------
    # PyTorch
    # ------------------------------------------------------------

    "torch",
    "torch.nn",
    "torch.nn.functional",
    "torch.serialization",
    "torch.cuda",
    "torch.cuda.amp",
    "torch.backends",
    "torch.backends.cuda",
    "torch.backends.cudnn",

    # ------------------------------------------------------------
    # TorchVision
    # ------------------------------------------------------------

    "torchvision",
    "torchvision.models",
    "torchvision.models.convnext",
    "torchvision.models.mobilenetv2",
    "torchvision.models.mobilenet",
    "torchvision.models.resnet",
    "torchvision.transforms",
    "torchvision.transforms.functional",
    "torchvision.ops",

    # ------------------------------------------------------------
    # XGBoost
    # ------------------------------------------------------------

    "xgboost",
    "xgboost.core",
    "xgboost.sklearn",
    "xgboost.training",
    "xgboost.data",

    # ------------------------------------------------------------
    # AI / ML dependencies
    # ------------------------------------------------------------

    "sklearn",
    "sklearn.decomposition",
    "sklearn.covariance",
    "sklearn.utils",
    "sklearn.utils.extmath",

    "scipy",
    "scipy.linalg",
    "scipy.sparse",
    "scipy.sparse.linalg",

    # ------------------------------------------------------------
    # Security
    # ------------------------------------------------------------

    "cryptography",
    "cryptography.fernet",
    "cryptography.hazmat",
    "cryptography.hazmat.primitives",
    "cryptography.hazmat.primitives.kdf",
    "cryptography.hazmat.primitives.kdf.pbkdf2",

    "pyotp",
    "qrcode",
    "qrcode.constants",
    "qrcode.image",
    "qrcode.image.pil",

    # ------------------------------------------------------------
    # Reports / PDF
    # ------------------------------------------------------------

    "reportlab",
    "reportlab.lib",
    "reportlab.lib.pagesizes",
    "reportlab.lib.units",
    "reportlab.lib.colors",
    "reportlab.lib.styles",
    "reportlab.lib.enums",
    "reportlab.platypus",
    "reportlab.pdfbase",
    "reportlab.pdfbase.ttfonts",
    "reportlab.graphics",
    "reportlab.graphics.shapes",
    "reportlab.graphics.renderPDF",

    "arabic_reshaper",
    "bidi",
    "bidi.algorithm",

    # ------------------------------------------------------------
    # Audio / voice
    # ------------------------------------------------------------

    "pygame",
    "pyttsx3",
    "pyttsx3.drivers",
    "pyttsx3.drivers.sapi5",

    # ------------------------------------------------------------
    # Networking
    # ------------------------------------------------------------

    "requests",
    "urllib3",

    # ------------------------------------------------------------
    # Application-specific modules
    # ------------------------------------------------------------

    "core.inference.nlmerge_inference",
    "src.models.resnet.resnet50",

    # ------------------------------------------------------------
    # Python standard library
    # ------------------------------------------------------------

    "modulefinder",
    "collections.abc",
    "dis",
    "opcode",
    "ast",
    "types",

    "importlib",
    "importlib.machinery",
    "importlib.util",
    "importlib.abc",

    "pkgutil",
    "xml.etree.ElementTree",
    "xml.parsers.expat",

    "email.mime.text",
    "email.mime.multipart",

    "html.parser",
    "http.cookiejar",
    "urllib.request",
    "urllib.parse",

    "typing",
    "dataclasses",
    "enum",
    "functools",
    "itertools",
    "operator",

    "token",
    "tokenize",
    "linecache",
    "traceback",
    "warnings",
    "weakref",
    "copy",
    "pprint",
    "textwrap",
    "string",
    "re",
    "io",

    "os",
    "sys",
    "time",
    "datetime",
    "random",
    "math",
    "json",
    "pathlib",
    "glob",
    "shutil",
    "tempfile",
    "subprocess",
    "threading",
    "multiprocessing",
    "logging",
    "argparse",
    "configparser",
    "csv",
    "pickle",
    "sqlite3",
    "hashlib",
    "hmac",
    "secrets",
    "base64",
    "binascii",
    "struct",
    "codecs",
    "locale",
    "gettext",

    "platform",
    "socket",
    "uuid",
    "unittest",
    "unittest.mock",
]


# Remove duplicate hidden imports
hiddenimports = list(dict.fromkeys(hiddenimports))


# ================================================================
# EXCLUDES
# ================================================================

excludes = [

    # ONNX
    "onnx",
    "onnxscript",
    "onnx_ir",
    "onnxruntime",
    "torch.onnx",

    # Audio
    "torchaudio",

    # Visualization / notebooks
    "matplotlib",
    "tkinter",
    "IPython",
    "jupyter",
    "notebook",

    # Testing
    "pytest",
    "pluggy",
    "iniconfig",

    # Documentation
    "sphinx",
    "docutils",

    # Unused packages
    "pandas",
    "sqlalchemy",
    "numba",
    "llvmlite",
    "tensorboard",
    "wandb",
    "sentry_sdk",

    # Optional medical / research packages
    "fitz",
    "pymupdf",
    "captum",
    "shap",
    "lime",
    "easyocr",
    "medpy",
    "SimpleITK",
    "itk",
    "kornia",
    "imgaug",
    "albumentations",
    "optuna",
]


# ================================================================
# ANALYSIS
# ================================================================

print("\n" + "=" * 65)
print(" Starting PyInstaller Analysis")
print("=" * 65)

a = Analysis(
    ["GUI_update.py"],

    pathex=[
        PROJECT_ROOT,
        SITE_PACKAGES,
    ],

    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,

    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],

    excludes=excludes,

    noarchive=False,
    optimize=0,
)


# ================================================================
# PYZ
# ================================================================

pyz = PYZ(a.pure)


# ================================================================
# EXE
# ================================================================

exe = EXE(
    pyz,
    a.scripts,
    [],

    exclude_binaries=True,

    name="LiverAI",

    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,

    runtime_tmpdir=None,

    console=False,
    disable_windowed_traceback=False,

    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,

    icon=project_path("assets/favicon.ico"),
)


# ================================================================
# COLLECT
# ================================================================

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,

    strip=False,
    upx=False,
    upx_exclude=[],

    name="LiverAI",
)

print("\n" + "=" * 65)
print(" LiverAI SPEC configuration completed")
print("=" * 65)
