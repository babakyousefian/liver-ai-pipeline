# tools/hardware_check.py
# -*- coding: utf-8 -*-
"""
Hardware Capability Checker — Liver AI Desktop
================================================
Only INFERENCE. No training, no OOD.

Checks:
  - CPU cores
  - RAM (total + available)
  - GPU (NVIDIA via nvidia-smi, optional)
  - VRAM (if GPU present)
  - Free disk space

Returns exit code:
  0 = PASS (or WARN with user consent)
  1 = FAIL (system too weak — abort installation)

Output can be saved as JSON with --json flag.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys

# ---------- psutil (optional but recommended) ----------
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


# ============================================================
# Thresholds (inference-only)
# ============================================================
THRESHOLDS = {
    "cpu_cores_min": 4,
    "cpu_cores_rec": 8,
    "ram_gb_min": 8,
    "ram_gb_rec": 16,
    "vram_gb_min": 4,
    "vram_gb_rec": 6,
    "disk_gb_min": 10,
    "disk_gb_rec": 20,
}


# ============================================================
# Individual checks
# ============================================================
def check_cpu() -> dict:
    """Return {status, value, note}."""
    cores = os.cpu_count() or 0
    info = {
        "name": platform.processor() or "Unknown",
        "cores": cores,
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
    }
    if cores >= THRESHOLDS["cpu_cores_rec"]:
        info["status"] = "GOOD"
    elif cores >= THRESHOLDS["cpu_cores_min"]:
        info["status"] = "ACCEPTABLE"
    else:
        info["status"] = "FAIL"
    return info


def check_ram() -> dict:
    if not HAS_PSUTIL:
        return {"status": "UNKNOWN", "note": "psutil not installed"}
    mem = psutil.virtual_memory()
    total_gb = mem.total / (1024 ** 3)
    avail_gb = mem.available / (1024 ** 3)
    info = {
        "total_gb": round(total_gb, 1),
        "available_gb": round(avail_gb, 1),
    }
    if total_gb >= THRESHOLDS["ram_gb_rec"] and avail_gb >= 4:
        info["status"] = "GOOD"
    elif total_gb >= THRESHOLDS["ram_gb_min"] and avail_gb >= 2:
        info["status"] = "ACCEPTABLE"
    else:
        info["status"] = "FAIL"
    return info


def check_gpu() -> dict:
    """Try nvidia-smi. GPU is optional but recommended for XAI speed."""
    info = {"present": False, "name": None, "vram_gb": None}
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0 or not result.stdout.strip():
            info["status"] = "NO_GPU"
            info["note"] = "Will run on CPU (slower for XAI)"
            return info

        # Use first GPU
        line = result.stdout.strip().split("\n")[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            info["present"] = True
            info["name"] = parts[0]
            vram_mb = int(parts[1])
            info["vram_gb"] = round(vram_mb / 1024, 1)

            if info["vram_gb"] >= THRESHOLDS["vram_gb_rec"]:
                info["status"] = "GOOD"
            elif info["vram_gb"] >= THRESHOLDS["vram_gb_min"]:
                info["status"] = "ACCEPTABLE"
            else:
                info["status"] = "LOW_VRAM"
        else:
            info["status"] = "NO_GPU"
            info["note"] = "Could not parse nvidia-smi output"
    except FileNotFoundError:
        info["status"] = "NO_GPU"
        info["note"] = "nvidia-smi not found (no NVIDIA GPU)"
    except subprocess.TimeoutExpired:
        info["status"] = "UNKNOWN"
        info["note"] = "nvidia-smi timed out"
    except Exception as e:
        info["status"] = "UNKNOWN"
        info["note"] = f"GPU check error: {e}"
    return info


def check_disk() -> dict:
    """Check free disk on the drive where the app is installed."""
    try:
        # Drive of current file
        drive = os.path.splitdrive(os.path.abspath(__file__))[0] or "C:"
        target = drive + "\\"
        total, used, free = shutil.disk_usage(target)
        free_gb = free / (1024 ** 3)
        info = {
            "drive": drive,
            "free_gb": round(free_gb, 1),
            "total_gb": round(total / (1024 ** 3), 1),
        }
        if free_gb >= THRESHOLDS["disk_gb_rec"]:
            info["status"] = "GOOD"
        elif free_gb >= THRESHOLDS["disk_gb_min"]:
            info["status"] = "ACCEPTABLE"
        else:
            info["status"] = "FAIL"
        return info
    except Exception as e:
        return {"status": "UNKNOWN", "note": str(e)}


# ============================================================
# Overall verdict
# ============================================================
def compute_verdict(results: dict) -> dict:
    """
    Rules:
      - CPU FAIL → abort
      - RAM FAIL → abort
      - Disk FAIL → abort
      - GPU absent / low VRAM → warn, but allow (CPU mode works)
      - Any ACCEPTABLE → warn but allow
    """
    hard_fails = []
    warnings = []

    for name in ("cpu", "ram", "disk"):
        st = results[name].get("status")
        if st == "FAIL":
            hard_fails.append(name)
        elif st == "ACCEPTABLE":
            warnings.append(f"{name}: acceptable but not optimal")

    gpu_st = results["gpu"].get("status")
    if gpu_st in ("NO_GPU", "UNKNOWN"):
        warnings.append("No NVIDIA GPU — XAI will be slow (~10-30s/image)")
    elif gpu_st == "LOW_VRAM":
        warnings.append("GPU VRAM < 4GB — XAI may be slow or fail")
    elif gpu_st == "ACCEPTABLE":
        warnings.append("GPU VRAM 4-6GB — acceptable")

    if hard_fails:
        return {
            "verdict": "FAIL",
            "hard_fails": hard_fails,
            "warnings": warnings,
            "message": f"System too weak: {', '.join(hard_fails)} below minimum",
        }
    if warnings:
        return {
            "verdict": "WARN",
            "hard_fails": [],
            "warnings": warnings,
            "message": "System meets minimum but has warnings",
        }
    return {
        "verdict": "PASS",
        "hard_fails": [],
        "warnings": [],
        "message": "System meets all recommended specs",
    }


# ============================================================
# Reporting
# ============================================================
ICONS = {"GOOD": "✅", "ACCEPTABLE": "⚠️ ", "FAIL": "❌",
         "NO_GPU": "ℹ️ ", "LOW_VRAM": "⚠️ ", "UNKNOWN": "❓"}


def print_report(results: dict, verdict: dict):
    print("=" * 64)
    print("  HARDWARE COMPATIBILITY CHECK — Liver AI Desktop")
    print("=" * 64)

    # CPU
    cpu = results["cpu"]
    print(f"\n  {ICONS.get(cpu['status'], '?')} CPU")
    print(f"     Name    : {cpu['name']}")
    print(f"     Cores   : {cpu['cores']}  "
          f"(min={THRESHOLDS['cpu_cores_min']}, "
          f"rec={THRESHOLDS['cpu_cores_rec']})")
    print(f"     OS      : {cpu['os']}  ({cpu['machine']})")
    print(f"     Status  : {cpu['status']}")

    # RAM
    ram = results["ram"]
    print(f"\n  {ICONS.get(ram.get('status'), '?')} RAM")
    if "total_gb" in ram:
        print(f"     Total   : {ram['total_gb']} GB")
        print(f"     Free    : {ram['available_gb']} GB")
    print(f"     Status  : {ram.get('status', 'UNKNOWN')}")

    # GPU
    gpu = results["gpu"]
    print(f"\n  {ICONS.get(gpu.get('status'), '?')} GPU")
    if gpu.get("present"):
        print(f"     Name    : {gpu['name']}")
        print(f"     VRAM    : {gpu['vram_gb']} GB")
    else:
        print(f"     Present : No")
        print(f"     Note    : {gpu.get('note', 'N/A')}")
    print(f"     Status  : {gpu.get('status', 'UNKNOWN')}")

    # Disk
    disk = results["disk"]
    print(f"\n  {ICONS.get(disk.get('status'), '?')} DISK ({disk.get('drive', '?')})")
    print(f"     Free    : {disk.get('free_gb', '?')} GB  "
          f"(min={THRESHOLDS['disk_gb_min']}, "
          f"rec={THRESHOLDS['disk_gb_rec']})")
    print(f"     Status  : {disk.get('status', 'UNKNOWN')}")

    # Verdict
    print("\n" + "=" * 64)
    print("  VERDICT")
    print("=" * 64)
    if verdict["verdict"] == "PASS":
        print("  ✅ PASS — System meets all recommendations.")
    elif verdict["verdict"] == "WARN":
        print("  ⚠️  WARN — System is usable but has warnings:")
        for w in verdict["warnings"]:
            print(f"       • {w}")
    else:
        print("  ❌ FAIL — System is below minimum requirements:")
        for f in verdict["hard_fails"]:
            print(f"       • {f}: {results[f].get('status')}")
    print(f"\n  {verdict['message']}")


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true",
                    help="Output JSON only (for installer parsing)")
    ap.add_argument("--json-out", default=None,
                    help="Save JSON to this path")
    args = ap.parse_args()

    results = {
        "cpu":  check_cpu(),
        "ram":  check_ram(),
        "gpu":  check_gpu(),
        "disk": check_disk(),
        "thresholds": THRESHOLDS,
        "platform": platform.platform(),
        "python": sys.version,
    }
    verdict = compute_verdict(results)
    results["verdict"] = verdict

    if args.json:
        out = json.dumps(results, indent=2, ensure_ascii=False)
        print(out)
    else:
        print_report(results, verdict)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nJSON saved: {args.json_out}")

    return 0 if verdict["verdict"] in ("PASS", "WARN") else 1


if __name__ == "__main__":
    sys.exit(main())
