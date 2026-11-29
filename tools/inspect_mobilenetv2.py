# tools/inspect_mobilenetv2.py
# -*- coding: utf-8 -*-
"""
MobileNetV2 Checkpoint Inspector — v2 (compact, no optimizer spam)
===================================================================
Usage:
    python tools/inspect_mobilenetv2.py
    python tools/inspect_mobilenetv2.py --ckpt "..." --dump-json
    python tools/inspect_mobilenetv2.py --out report.txt

Notes:
  - optimizer_state_dict / scheduler_state_dict are shown ONLY as summary
    (size, first key) — never dumped.
  - Writes a .txt report next to the checkpoint by default.
"""

from __future__ import annotations
import os, sys, json, argparse
from collections import Counter, OrderedDict
from typing import Any, Dict, List, Tuple

import torch

try:
    from torchvision import models as tv_models
    HAS_TV = True
except Exception as e:
    HAS_TV = False
    print(f"WARN torchvision not available: {e}")

DEFAULT_CKPT = (
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
    r"\finalReports\bestModels\MobileNetV2\mobilenetv2BEST.pth"
)

SEP = "=" * 80
SUB = "-" * 80


class Tee:
    """Write to both stdout and a file."""
    def __init__(self, *files):
        self.files = files
    def write(self, s):
        for f in self.files:
            f.write(s)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()


def _fmt_bytes(n: int) -> str:
    for u in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.2f} {u}"
        n /= 1024
    return f"{n:.2f} TB"


def _extract_state_dict(ckpt: Any) -> Tuple[Dict[str, torch.Tensor], str]:
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model", "net",
                    "ema", "ema_state_dict", "weights", "model_state"):
            if key in ckpt and isinstance(ckpt[key], dict):
                if ckpt[key] and any(hasattr(v, "shape") for v in ckpt[key].values()):
                    return ckpt[key], key
        if ckpt and all(hasattr(v, "shape") for v in ckpt.values()):
            return ckpt, "<top-level>"
    raise ValueError("Could not extract state_dict from checkpoint.")


def _is_tensor(v: Any) -> bool:
    return hasattr(v, "shape") and hasattr(v, "dtype")


def _count_params(sd: Dict[str, torch.Tensor]) -> int:
    return sum(int(t.numel()) for t in sd.values() if hasattr(t, "numel"))


def _print_meta(ckpt: Any):
    """Print metadata safely, WITHOUT dumping big optimizer state."""
    print(SEP)
    print("  METADATA (non-tensor keys)")
    print(SEP)
    if not isinstance(ckpt, dict):
        print(f"  (top-level is {type(ckpt).__name__}, not a dict)")
        return
    for k, v in ckpt.items():
        if _is_tensor(v):
            continue
        if k in ("optimizer_state_dict", "optimizer", "opt_state"):
            # Summarize only
            try:
                n_state = len(v.get("state", {}))
                first_key = next(iter(v.get("state", {})), None)
            except Exception:
                n_state, first_key = "?", "?"
            print(f"  {k}: <OPTIMIZER STATE — {n_state} entries, "
                  f"first_key={first_key}> (skipped)")
            continue
        if k in ("scheduler_state_dict", "scheduler", "sched_state"):
            print(f"  {k}: {v}")
            continue
        # Standard metadata
        s = str(v)
        if len(s) > 240:
            s = s[:240] + " ...(truncated)"
        print(f"  {k}: {s}")
    print()


def inspect(ckpt_path: str, dump_json: bool = False) -> Dict[str, Any]:

    print(SEP)
    print("  MobileNetV2 Checkpoint & Architecture Inspector (v2)")
    print(SEP)
    print()

    if not os.path.exists(ckpt_path):
        print(f"ERROR: file not found: {ckpt_path}")
        return {}

    size_b = os.path.getsize(ckpt_path)
    print(f"Path   : {ckpt_path}")
    print(f"Size   : {_fmt_bytes(size_b)}")
    print()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"Top-level type : {type(ckpt).__name__}")
    if isinstance(ckpt, dict):
        print(f"Top keys       : {list(ckpt.keys())}")
    print()

    _print_meta(ckpt)

    sd, source = _extract_state_dict(ckpt)
    print(SEP)
    print("  STATE DICT")
    print(SEP)
    print(f"  Extracted from : '{source}'")
    print(f"  Tensors        : {len(sd)}")
    print(f"  Total params   : {_count_params(sd):,}")
    print()

    keys = list(sd.keys())

    # First 30
    print(SUB)
    print("  FIRST 30 TENSORS")
    print(SUB)
    for k in keys[:30]:
        v = sd[k]
        print(f"  {k:60s} shape={str(tuple(v.shape)):24s} "
              f"dtype={str(v.dtype):14s} n={v.numel():,}")

    # Last 30
    print()
    print(SUB)
    print("  LAST 30 TENSORS (classifier / head)")
    print(SUB)
    for k in keys[-30:]:
        v = sd[k]
        print(f"  {k:60s} shape={str(tuple(v.shape)):24s} "
              f"dtype={str(v.dtype):14s} n={v.numel():,}")
    print()

    # Top-level prefixes
    print(SUB)
    print("  TOP-LEVEL MODULE PREFIXES")
    print(SUB)
    prefixes = Counter(k.split(".")[0] for k in keys)
    for p, c in prefixes.most_common():
        print(f"  {p:30s} -> {c} tensors")
    print()

    # 2-level breakdown
    print(SUB)
    print("  2-LEVEL MODULE BREAKDOWN")
    print(SUB)
    two = Counter()
    for k in keys:
        parts = k.split(".")
        two[".".join(parts[:2]) if len(parts) >= 2 else parts[0]] += 1
    for p, c in sorted(two.items()):
        print(f"  {p:40s} -> {c} tensors")
    print()

    # Classifier analysis
    print(SUB)
    print("  CLASSIFIER HEAD ANALYSIS")
    print(SUB)
    cls_keys = [k for k in keys if k.startswith("classifier")]
    if not cls_keys:
        print("  (no 'classifier.*' keys)")
    else:
        for k in cls_keys:
            v = sd[k]
            print(f"  {k:40s} shape={tuple(v.shape)}  n={v.numel():,}")
        # Find final weight
        final = None
        for k in cls_keys:
            if k.endswith(".weight"):
                final = k
        if final:
            w = sd[final]
            if w.dim() == 2:
                out_f, in_f = w.shape
                print(f"\n  -> Final: Linear(in={in_f}, out={out_f})")
            elif w.dim() == 4:
                out_f, in_f, kh, kw = w.shape
                print(f"\n  -> Final: Conv2d(in={in_f}, out={out_f}, "
                      f"k={kh}x{kw})")
    print()

    # Architecture detection
    print(SUB)
    print("  ARCHITECTURE DETECTION")
    print(SUB)
    stem = sd.get("features.0.0.weight")
    if stem is not None:
        print(f"  features.0.0.weight shape = {tuple(stem.shape)}")
        if tuple(stem.shape) == (32, 3, 3, 3):
            print("  -> matches MobileNetV2 stem Conv2d(3,32,3,s=2)")
        else:
            print("  -> NOT the standard MobileNetV2 stem")
    inv = [k for k in keys if ".conv.0.0.weight" in k]
    print(f"  Inverted-residual markers: {len(inv)}")
    if inv:
        print(f"    first: {inv[0]}  shape={tuple(sd[inv[0]].shape)}")
    print()

    # Reconstruction attempts
    if HAS_TV:
        print(SUB)
        print("  RECONSTRUCTION WITH torchvision.models.mobilenet_v2")
        print(SUB)
        best_n = None
        for n_cls in (4, 2, 3, 5, 1000):
            try:
                m = tv_models.mobilenet_v2(weights=None, num_classes=n_cls)
                r = m.load_state_dict(sd, strict=False)
                miss = [x for x in r.missing_keys if "num_batches_tracked" not in x]
                unexp = list(r.unexpected_keys)
                tag = "EXACT" if (not miss and not unexp) else ""
                print(f"  num_classes={n_cls:4d}  missing={len(miss):3d}  "
                      f"unexpected={len(unexp):3d}  {tag}")
                if not miss and not unexp:
                    best_n = n_cls
                    break
                if n_cls == 4:
                    if miss:
                        print(f"    missing[:5] = {miss[:5]}")
                    if unexp:
                        print(f"    unexpected[:5] = {unexp[:5]}")
            except Exception as e:
                print(f"  num_classes={n_cls}: FAILED ({e})")

        if best_n is None:
            best_n = 4

        try:
            m = tv_models.mobilenet_v2(weights=None, num_classes=best_n)
            m.load_state_dict(sd, strict=False)
            m.eval()
            with torch.no_grad():
                out = m(torch.randn(1, 3, 224, 224))
            print(f"\n  Dummy forward (1,3,224,224) -> {tuple(out.shape)} "
                  f"(num_classes={best_n})")
        except Exception as e:
            print(f"\n  WARN forward test failed: {e}")

        # strict load test for n=4
        try:
            m = tv_models.mobilenet_v2(weights=None, num_classes=4)
            m.load_state_dict(sd, strict=True)
            print("\n  STRICT LOAD (num_classes=4): OK")
        except Exception as e:
            print(f"\n  STRICT LOAD (num_classes=4): FAILED")
            print(f"    {str(e)[:200]}")
    print()

    # JSON dump
    out_json = None
    if dump_json:
        out_json = ckpt_path.replace(".pth", "_inspection.json")
        dump = {
            "path": ckpt_path,
            "size_bytes": size_b,
            "top_keys": list(ckpt.keys()) if isinstance(ckpt, dict) else None,
            "state_dict_key": source,
            "num_tensors": len(sd),
            "total_params": _count_params(sd),
            "tensors": {k: {"shape": list(v.shape),
                            "dtype": str(v.dtype),
                            "numel": int(v.numel())}
                        for k, v in sd.items()},
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(dump, f, indent=2)
        print(f"JSON dump saved: {out_json}")
        print()

    print(SEP)
    print("  DONE — copy-paste this ENTIRE output (or attach the .txt)")
    print(SEP)
    return {"state_dict": sd, "source": source, "json_dump": out_json}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--dump-json", action="store_true")
    ap.add_argument("--out", default=None,
                    help="Path to .txt report (default: <ckpt>_inspection.txt)")
    args = ap.parse_args()

    out = args.out
    if out is None:
        out = args.ckpt.replace(".pth", "_inspection.txt")

    orig = sys.stdout
    f = open(out, "w", encoding="utf-8")
    sys.stdout = Tee(orig, f)
    try:
        inspect(args.ckpt, dump_json=args.dump_json)
    finally:
        sys.stdout = orig
        f.close()
    print(f"\nReport written to: {out}")


if __name__ == "__main__":
    main()