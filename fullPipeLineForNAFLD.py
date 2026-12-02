# fullPipeLineForNAFLD.py
# -*- coding: utf-8 -*-
"""
Best Model Manager — Best-Model Selector for the KD Ensemble
=============================================================
Interactive CLI (Typer + Rich) with 4 menu options:

  0) Exit
  1) Post-Processing  → runs postProcessingAlgorithms.py
  2) Find the Best Model  → scans all 9 KD models, reads test accuracy,
                            ranks them, copies the winner to the output dir
  3) Final Full Fine-Tune within KDE  (placeholder — coming soon)

Author: Babak Yousefian
"""

from __future__ import annotations

# ============================================================
# Silence noisy third-party warnings — MUST be before imports
# ============================================================
import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import warnings
warnings.filterwarnings("ignore", message=".*fitz.*deprecated.*")
warnings.filterwarnings("ignore", message=".*pymupdf.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="pygame")

# Filter out "Seed set to" prints from imported modules
import builtins
_original_print = builtins.print
def _filtered_print(*args, **kwargs):
    if args and isinstance(args[0], str) and "Seed set to" in args[0]:
        return
    _original_print(*args, **kwargs)
builtins.print = _filtered_print

import os
import sys
import json
import shutil
import subprocess
import traceback
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm, IntPrompt, FloatPrompt
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn,
    TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn,
)
from rich.align import Align
from rich.text import Text
from rich.rule import Rule
from rich.layout import Layout
from rich.live import Live
from rich.markdown import Markdown
from rich.tree import Tree
from rich import box

# =====================================================
# CONSTANTS
# =====================================================
BASE_DIR = Path(
    r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
)
POST_PROCESSING_SCRIPT = BASE_DIR / "postProcessingAlgorithms.py"
OUTPUT_DIR = BASE_DIR / "finalReports" / "bestModels" / "BestKDEfinalModel"
OUTPUT_CKPT_NAME = "bestKDEfinalModel.pth"

# All 9 candidate checkpoints
CANDIDATES: Dict[str, Path] = {
    "AlexNet": Path(
        r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
        r"\finalReports\bestModels\bestKDEnsembles\AlexNet"
        r"\convnext_to_alexnet_kd_best.pth"
    ),
    "CNNLSTM": Path(
        r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
        r"\finalReports\bestModels\bestKDEnsembles\CNNLSTM"
        r"\convNeXtCNNLSTM_Best.pth"
    ),
    "ConvNeXt": Path(
        r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
        r"\finalReports\bestModels\bestKDEnsembles\ConvNeXtFromNLMerge"
        r"\convnext_from_nlmerge_best.pth"
    ),
    "DenseNet121": Path(
        r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
        r"\finalReports\bestModels\bestKDEnsembles\DenseNet121"
        r"\kd_densenet_best.pth"
    ),
    "MobileNetV2": Path(
        r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
        r"\finalReports\bestModels\bestKDEnsembles\MobileNetV2"
        r"\mobilenetv2_kd_best.pth"
    ),
    "MobileNetV2-Deployable": Path(
        r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
        r"\finalReports\bestModels\bestKDEnsembles\NLMergeDeployable"
        r"\nlmerge_deployable_exact.pth"
    ),
    "SwinTransformer": Path(
        r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
        r"\finalReports\bestModels\bestKDEnsembles\SwinTransformer"
        r"\kd_swin_best.pth"
    ),
    "VGG16": Path(
        r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
        r"\finalReports\bestModels\bestKDEnsembles\VGG16"
        r"\convnext_to_vgg16_kd_best.pth"
    ),
    "ViT": Path(
        r"C:\Users\liana\Documents\pythonProjects\FinalTasks"
        r"\finalReports\bestModels\bestKDEnsembles\ViT"
        r"\convnext_to_vit_kd_best.pth"
    ),
}


# =====================================================
# BANNER
# =====================================================
LOGO = r"""
 ██████╗ ███████╗███████╗████████╗    ███╗   ███╗ ██████╗ ██████╗ ███████╗██╗
 ██╔══██╗██╔════╝██╔════╝╚══██╔══╝    ████╗ ████║██╔═══██╗██╔══██╗██╔════╝██║
 ██████╔╝█████╗  ███████╗   ██║       ██╔████╔██║██║   ██║██║  ██║█████╗  ██║
 ██╔══██╗██╔══╝  ╚════██║   ██║       ██║╚██╔╝██║██║   ██║██║  ██║██╔══╝  ██║
     ██████╔╝███████╗███████║   ██║       ██║ ╚═╝ ██║╚██████╔╝██████╔╝███████╗███████╗
     ╚═════╝ ╚══════╝╚══════╝   ╚═╝       ╚═╝     ╚═╝ ╚═════╝ ╚═════╝ ╚══════╝╚══════╝
"""

DEVELOPER = r"""
    ╔═══════════════════════════════════════════════════════════════════╗
    ║              BEST MODEL MANAGER — KDE EDITION                     ║
    ║          Knowledge Distillation Ensemble Selector                 ║
    ║                    developed by Babak                              ║
    ╚═══════════════════════════════════════════════════════════════════╝
"""


# =====================================================
# CONSOLE
# =====================================================
console = Console()

app = typer.Typer(
    name="best-model-manager",
    help="Best-Model Manager for KD Ensemble — Post-Processing, "
         "Best-Model Selection, and Final Fine-Tune.",
    add_completion=False,
    rich_markup_mode="rich",
)


# =====================================================
# BANNER HELPERS
# =====================================================
def print_banner():
    """Print the full ASCII banner."""
    import time
    console.clear()
    console.print()
    for line in LOGO.splitlines():
        console.print(Align.center(Text(line, style="bold cyan")))
    console.print()
    for line in DEVELOPER.splitlines():
        console.print(Align.center(Text(line, style="bold magenta")))
    console.print()
    time.sleep(9)


def print_header():
    """Print the small header above the menu."""
    console.print()
    console.print(Panel.fit(
        "[bold green]🧬  BEST MODEL MANAGER — KDE EDITION  🧬[/bold green]\n"
        "[dim italic]Post-Processing · Best-Model Selection · Final Fine-Tune[/dim italic]",
        border_style="bright_cyan",
        padding=(1, 4),
    ))
    console.print()


# =====================================================
# MENU
# =====================================================
def show_menu():
    """Display the main menu with Rich."""
    table = Table(
        title="[bold cyan]📋 Main Menu[/bold cyan]",
        box=box.ROUNDED,
        border_style="bright_blue",
        header_style="bold magenta",
        title_style="bold cyan",
        show_lines=True,
    )
    table.add_column("#", style="bold yellow", width=4, justify="center")
    table.add_column("Action", style="bold white", width=42)
    table.add_column("Description", style="dim white", width=48)

    table.add_row(
        "0", "🚪 Exit",
        "Leave the Best Model Manager",
    )
    table.add_row(
        "1", "🔧 Post-Processing",
        "Run postProcessingAlgorithms.py (advanced post-processing)",
    )
    table.add_row(
        "2", "🏆 Find the Best Model",
        "Scan 9 KD models → rank by test accuracy → copy the winner",
    )
    table.add_row(
        "3", "🧠 Final Full Fine-Tune within KDE",
        "Coming soon (placeholder)",
    )
    console.print(table)


# =====================================================
# ACTION 0: EXIT
# =====================================================
def action_exit():
    console.print()
    console.print(Panel.fit(
        "[bold yellow]👋 Goodbye! Thanks for using Best Model Manager.[/bold yellow]\n"
        "[dim italic]See you next time! 🚀[/dim italic]",
        border_style="yellow",
        padding=(1, 4),
    ))
    console.print()


# =====================================================
# ACTION 1: POST-PROCESSING
# =====================================================
def action_post_processing():
    """Run postProcessingAlgorithms.py."""
    print_header()
    console.print(Rule("[bold cyan]🔧 Post-Processing[/bold cyan]"))
    console.print()

    if not POST_PROCESSING_SCRIPT.exists():
        console.print(Panel.fit(
            f"[bold red]❌ Post-processing script not found:[/bold red]\n"
            f"[yellow]{POST_PROCESSING_SCRIPT}[/yellow]\n\n"
            f"[dim]Expected file: postProcessingAlgorithms.py in project root.[/dim]",
            border_style="red",
            padding=(1, 4),
        ))
        return

    console.print(Panel.fit(
        "[bold cyan]⚙️  Post-Processing[/bold cyan]\n\n"
        f"[cyan]Script:[/cyan]\n[dim]{POST_PROCESSING_SCRIPT}[/dim]\n\n"
        "[dim]This will launch the post-processing pipeline in a new process.[/dim]",
        border_style="cyan",
        padding=(1, 4),
    ))

    if not Confirm.ask(
        "\n[bold yellow]🚀 Run postProcessingAlgorithms.py?[/bold yellow]",
        default=True,
    ):
        return

    console.print()
    try:
        # Run the script with the same Python interpreter
        cmd = [sys.executable, str(POST_PROCESSING_SCRIPT)]
        console.print(f"[dim]$ {' '.join(cmd)}[/dim]")
        console.print()
        proc = subprocess.run(
            cmd,
            cwd=str(BASE_DIR),
            check=False,
        )
        console.print()
        if proc.returncode == 0:
            console.print(Panel.fit(
                "[bold green]✅ Post-processing completed successfully![/bold green]\n"
                f"[dim]Exit code: {proc.returncode}[/dim]",
                border_style="green",
                padding=(1, 4),
            ))
        else:
            console.print(Panel.fit(
                f"[bold red]❌ Post-processing exited with code {proc.returncode}[/bold red]\n"
                "[yellow]Check the log above for details.[/yellow]",
                border_style="red",
                padding=(1, 4),
            ))
    except Exception as e:
        console.print(Panel.fit(
            f"[bold red]❌ Failed to run post-processing:[/bold red]\n{e}",
            border_style="red",
            padding=(1, 4),
        ))
        traceback.print_exc()


# =====================================================
# ACTION 2: FIND THE BEST MODEL
# =====================================================
# --- helpers to read test accuracy from a .pth ---
def _load_json_file(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _extract_acc_from_dict(data: Any) -> Optional[float]:
    """Try to find a test accuracy value in a nested dict."""
    if not isinstance(data, dict):
        return None
    # top-level keys
    for k in ("test_acc", "test_accuracy", "accuracy", "acc",
              "val_acc", "best_val_acc"):
        if k in data and data[k] is not None:
            try:
                return float(data[k])
            except (TypeError, ValueError):
                pass
    # nested "metrics"
    m = data.get("metrics")
    if isinstance(m, dict):
        for k in ("test_acc", "test_accuracy", "accuracy", "acc"):
            if k in m and m[k] is not None:
                try:
                    return float(m[k])
                except (TypeError, ValueError):
                    pass
    # nested "eval_*"
    for sub in data.values():
        if isinstance(sub, dict):
            for k in ("test_acc", "accuracy", "acc"):
                if k in sub and sub[k] is not None:
                    try:
                        return float(sub[k])
                    except (TypeError, ValueError):
                        pass
    return None


def _read_ckpt_acc(ckpt_path: Path) -> Tuple[Optional[float], str]:
    """
    Read accuracy from a .pth checkpoint.
    Returns (accuracy, source).
    Priority:
      1) direct keys in checkpoint dict
      2) metrics dict inside checkpoint
      3) sibling metrics.json (next to the .pth)
      4) sibling *_metrics.json / *_report.json
    """
    try:
        import torch
    except ImportError:
        return None, "torch missing"

    acc = None
    source = "unknown"

    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu",
                          weights_only=False)
    except Exception as e:
        return None, f"load error: {type(e).__name__}"

    # 1) direct keys in checkpoint
    if isinstance(ckpt, dict):
        for k in ("test_acc", "test_accuracy", "accuracy", "acc",
                  "deployable_acc", "merged_acc", "best_val_acc",
                  "best_acc", "val_acc"):
            if k in ckpt and ckpt[k] is not None:
                try:
                    acc = float(ckpt[k])
                    source = f"ckpt[{k!r}]"
                    break
                except (TypeError, ValueError):
                    pass

        # 2) metrics dict
        if acc is None and "metrics" in ckpt and isinstance(ckpt["metrics"], dict):
            for k in ("test_acc", "accuracy", "acc", "val_acc"):
                if k in ckpt["metrics"] and ckpt["metrics"][k] is not None:
                    try:
                        acc = float(ckpt["metrics"][k])
                        source = f"ckpt[metrics][{k!r}]"
                        break
                    except (TypeError, ValueError):
                        pass

    # 3) sibling metrics.json
    if acc is None:
        for cand in ckpt_path.parent.glob("*.json"):
            data = _load_json_file(cand)
            if data is None:
                continue
            a = _extract_acc_from_dict(data)
            if a is not None:
                acc = a
                source = cand.name
                break

    # 4) sibling report json with common names
    if acc is None:
        for name in ("metrics.json", "report.json", "summary.json"):
            p = ckpt_path.parent / name
            data = _load_json_file(p)
            if data:
                a = _extract_acc_from_dict(data)
                if a is not None:
                    acc = a
                    source = name
                    break

    return acc, source


def _scan_candidates() -> List[Dict[str, Any]]:
    """Scan all candidates, validate existence, read accuracies."""
    results: List[Dict[str, Any]] = []
    for name, path in CANDIDATES.items():
        row = {
            "name": name,
            "path": path,
            "exists": path.exists(),
            "size_mb": None,
            "acc": None,
            "acc_source": "—",
            "error": None,
        }
        if not path.exists():
            row["error"] = "missing file"
            results.append(row)
            continue
        try:
            row["size_mb"] = path.stat().st_size / (1024 * 1024)
        except Exception as e:
            row["error"] = f"stat error: {e}"
        try:
            acc, src = _read_ckpt_acc(path)
            row["acc"] = acc
            row["acc_source"] = src
        except Exception as e:
            row["error"] = f"read error: {e}"
        results.append(row)
    return results


def _rank_candidates(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort descending by accuracy; rows without accuracy go last."""
    return sorted(
        rows,
        key=lambda r: (r["acc"] is not None, r["acc"] or 0.0),
        reverse=True,
    )


def _display_candidates_table(rows: List[Dict[str, Any]], title: str):
    table = Table(
        title=f"[bold cyan]{title}[/bold cyan]",
        box=box.ROUNDED,
        border_style="bright_blue",
        header_style="bold magenta",
        show_lines=True,
    )
    table.add_column("#", style="bold yellow", width=3, justify="center")
    table.add_column("Model", style="bold white", width=24)
    table.add_column("Exists", width=8, justify="center")
    table.add_column("Size (MB)", width=11, justify="right")
    table.add_column("Test Acc", width=11, justify="right")
    table.add_column("Source", style="dim cyan", width=24)
    table.add_column("Error", style="red", width=20)

    for i, r in enumerate(rows, 1):
        exists = "✅" if r["exists"] else "❌"
        size = f"{r['size_mb']:.1f}" if r["size_mb"] is not None else "—"
        if r["acc"] is not None:
            acc_str = f"[bold green]{r['acc']*100:.2f}%[/bold green]"
        else:
            acc_str = "[red]N/A[/red]"
        err = r["error"] or ""
        table.add_row(
            str(i),
            r["name"],
            exists,
            size,
            acc_str,
            r["acc_source"],
            err[:20],
        )
    console.print(table)


def _copy_best_model(best: Dict[str, Any]) -> Path:
    """Copy the best model to the output directory."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = OUTPUT_DIR / OUTPUT_CKPT_NAME
    shutil.copy2(str(best["path"]), str(dst))
    return dst


def _write_selection_meta(best: Dict[str, Any], all_rows: List[Dict[str, Any]],
                          out_path: Path):
    meta = {
        "timestamp": datetime.now().isoformat(),
        "selected_model": best["name"],
        "test_acc": best["acc"],
        "source_path": str(best["path"]),
        "output_path": str(out_path),
        "size_mb": out_path.stat().st_size / (1024 * 1024),
        "all_candidates": [
            {
                "name": r["name"],
                "path": str(r["path"]),
                "exists": r["exists"],
                "test_acc": r["acc"],
                "source": r["acc_source"],
            }
            for r in all_rows
        ],
    }
    meta_path = OUTPUT_DIR / "selection_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta_path


def action_find_best_model():
    """Scan, rank, and copy the best model by test accuracy."""
    print_header()
    console.print(Rule("[bold cyan]🏆 Find the Best Model[/bold cyan]"))
    console.print()

    # ---- Scan ----
    with Progress(
        SpinnerColumn(style="cyan"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(style="cyan"),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Scanning candidates...", total=len(CANDIDATES))
        rows = []
        for name, path in CANDIDATES.items():
            row = {
                "name": name,
                "path": path,
                "exists": path.exists(),
                "size_mb": None,
                "acc": None,
                "acc_source": "—",
                "error": None,
            }
            if not path.exists():
                row["error"] = "missing file"
                rows.append(row)
                progress.advance(task)
                continue
            try:
                row["size_mb"] = path.stat().st_size / (1024 * 1024)
            except Exception as e:
                row["error"] = f"stat: {e}"
            try:
                acc, src = _read_ckpt_acc(path)
                row["acc"] = acc
                row["acc_source"] = src
            except Exception as e:
                row["error"] = f"read: {e}"
            rows.append(row)
            progress.advance(task)

    # ---- Validate ----
    existing = [r for r in rows if r["exists"]]
    missing = [r for r in rows if not r["exists"]]
    with_acc = [r for r in existing if r["acc"] is not None]
    without_acc = [r for r in existing if r["acc"] is None]

    console.print()
    if missing:
        console.print(Panel.fit(
            "[bold yellow]⚠️  Some candidates are missing[/bold yellow]\n"
            + "\n".join(f"[red]  ✗ {r['name']}: {r['path']}[/red]"
                        for r in missing),
            border_style="yellow",
            padding=(1, 2),
        ))
    if without_acc:
        console.print(Panel.fit(
            "[bold yellow]⚠️  Could not read accuracy for some candidates[/bold yellow]\n"
            + "\n".join(f"[yellow]  ? {r['name']}: source={r['acc_source']}[/yellow]"
                        for r in without_acc),
            border_style="yellow",
            padding=(1, 2),
        ))
    if not with_acc:
        console.print(Panel.fit(
            "[bold red]❌ No candidate has a readable test accuracy.[/bold red]\n"
            "[yellow]Cannot rank models. Please check the checkpoint formats.[/yellow]",
            border_style="red",
            padding=(1, 4),
        ))
        return

    # ---- Sort and display ----
    ranked = _rank_candidates(rows)
    _display_candidates_table(
        ranked,
        f"📊 Ranking ({len(with_acc)} readable, "
        f"{len(missing)} missing, {len(without_acc)} unknown)",
    )

    # ---- Best ----
    best = ranked[0]
    console.print()
    console.print(Panel.fit(
        f"[bold green]🏆 BEST MODEL[/bold green]\n\n"
        f"[cyan]Model:[/cyan]      [bold white]{best['name']}[/bold white]\n"
        f"[cyan]Test Acc:[/cyan]   [bold green]{best['acc']*100:.2f}%[/bold green]\n"
        f"[cyan]Source:[/cyan]     {best['acc_source']}\n"
        f"[cyan]Path:[/cyan]       [dim]{best['path']}[/dim]\n"
        f"[cyan]Size:[/cyan]       {best['size_mb']:.2f} MB",
        border_style="green",
        padding=(1, 4),
    ))

    # ---- Confirm ----
    if not Confirm.ask(
        f"\n[bold yellow]📥 Copy '{best['name']}' to "
        f"{OUTPUT_DIR / OUTPUT_CKPT_NAME}?[/bold yellow]",
        default=True,
    ):
        console.print("[dim]Cancelled.[/dim]")
        return

    # ---- Copy ----
    try:
        dst = _copy_best_model(best)
        meta_path = _write_selection_meta(best, ranked, dst)
        console.print()
        console.print(Panel.fit(
            f"[bold green]✅ Best model copied successfully![/bold green]\n\n"
            f"[cyan]📄 Output:[/cyan]  {dst}\n"
            f"[cyan]🧾 Metadata:[/cyan] {meta_path}\n"
            f"[cyan]📊 Size:[/cyan]    "
            f"{dst.stat().st_size / (1024 * 1024):.2f} MB",
            border_style="green",
            padding=(1, 4),
        ))
    except Exception as e:
        console.print(Panel.fit(
            f"[bold red]❌ Copy failed:[/bold red] {e}",
            border_style="red",
            padding=(1, 4),
        ))
        traceback.print_exc()


# =====================================================
# ACTION 3: FINAL FULL FINE-TUNE (PLACEHOLDER)
# =====================================================
def action_final_fine_tune():
    """Run Final Full Fine-Tune within KDE (Teacher NLMerge → Student ResNet50)."""
    print_header()
    console.print(Rule("[bold magenta]🧠 Final KD Ensemble — Teacher → Student[/bold magenta]"))
    console.print()

    # Check the KD module is importable
    try:
        import builtins
        _original_print = builtins.print

        def _filtered_print(*args, **kwargs):
            # Filter out "Seed set to" lines
            if args and isinstance(args[0], str) and "Seed set to" in args[0]:
                return
            _original_print(*args, **kwargs)

        builtins.print = _filtered_print
        from src.pipeLine.KnowledgeDistillationEnsembleAlgorithms.finalKDEnsembleFromTeacher import (
            main_pipeline as run_final_kd_ensemble,
            TEACHER_CKPT as KD_TEACHER_PATH,
            STUDENT_CKPT as KD_STUDENT_PATH,
            OUT_DIR as KD_OUT_DIR,
        )
        HAS_KD_FINAL = True
    except Exception as e:
        HAS_KD_FINAL = False
        import traceback
        console.print(Panel.fit(
            f"[bold red]❌ KD Final module not importable:[/bold red]\n{e}",
            border_style="red",
        ))
        traceback.print_exc()
        return

    # Path validation
    missing = []
    if not KD_TEACHER_PATH.exists():
        missing.append(str(KD_TEACHER_PATH))
    if not KD_STUDENT_PATH.exists():
        missing.append(str(KD_STUDENT_PATH))
    if missing:
        console.print(Panel.fit(
            "[bold red]❌ Missing checkpoint(s):[/bold red]\n"
            + "\n".join(f"[yellow]  • {p}[/yellow]" for p in missing),
            border_style="red",
        ))
        return

    # Show info panel
    console.print(Panel.fit(
        "[bold cyan]⚙️  Final KD Ensemble[/bold cyan]\n\n"
        f"[cyan]Teacher:[/cyan]  NLMerge (ConvNeXt + MobileNetV2 + XGBoost)\n"
        f"           [dim]{KD_TEACHER_PATH}[/dim]\n\n"
        f"[cyan]Student:[/cyan]  ResNet50 (warm-start from final_model.pth)\n"
        f"           [dim]{KD_STUDENT_PATH}[/dim]\n\n"
        f"[cyan]Output:[/cyan]   [dim]{KD_OUT_DIR}[/dim]\n\n"
        f"[dim]Pipeline:[/dim]\n"
        f"  • 3 seeds (42, 123, 2026) — each independent warm-start\n"
        f"  • KD: 100 epochs (all classes, equal weight)\n"
        f"  • Polish: 5 epochs (kept only if val_acc improves)\n"
        f"  • Ensemble: soft-prob averaging\n"
        f"  • TTA-16 (clinically valid — no rotation/flip)\n"
        f"  • CV5 + Bootstrap CI95 (2000)\n"
        f"  • Balanced Acc, F1 Macro, Cohen's Kappa, Quadratic Weighted Kappa\n"
        f"  • 25-page PDF report",
        border_style="magenta",
        padding=(1, 4),
    ))

    if not Confirm.ask(
        "\n[bold yellow]🚀 Run Final KD Ensemble?[/bold yellow]",
        default=True,
    ):
        return

    # Ask user for params (with sensible defaults)
    console.print()
    epochs_kd = IntPrompt.ask("KD epochs", default=100)
    epochs_polish = IntPrompt.ask("Polish epochs", default=5)
    n_tta = IntPrompt.ask("TTA variants (8/16/32)", default=16)
    n_bootstrap = IntPrompt.ask("Bootstrap samples (CI95)", default=2000)

    if not Confirm.ask(
        f"\n[bold yellow]Confirm: KD={epochs_kd}ep, Polish={epochs_polish}ep, "
        f"TTA={n_tta}, CI95={n_bootstrap}. Start?[/bold yellow]",
        default=True,
    ):
        return

    # Run
    try:
        result = run_final_kd_ensemble(
            epochs_kd=epochs_kd,
            epochs_polish=epochs_polish,
            n_tta=n_tta,
            n_bootstrap=n_bootstrap,
        )
        console.print()
        console.print(Panel.fit(
            f"[bold green]✅ Final KD Ensemble complete![/bold green]\n\n"
            f"[cyan]Final test acc (TTA-{n_tta}):[/cyan] "
            f"{result['accuracy_tta']*100:.2f}%\n"
            f"[cyan]Base test acc:[/cyan]   "
            f"{result['accuracy_base']*100:.2f}%\n"
            f"[cyan]CV5 mean:[/cyan]        "
            f"{result['cv5_mean']*100:.2f}%\n"
            f"[cyan]CI95 (acc):[/cyan]      "
            f"[{result['ci95']['ci95_low']*100:.2f}%, "
            f"{result['ci95']['ci95_high']*100:.2f}%]\n\n"
            f"[cyan]Model:[/cyan] {result['final_ckpt']}\n"
            f"[cyan]PDF:[/cyan]   {result['pdf']}",
            border_style="green",
            padding=(1, 4),
        ))
    except Exception as e:
        console.print(Panel.fit(
            f"[bold red]❌ KD Final failed:[/bold red] {e}",
            border_style="red",
        ))
        import traceback
        traceback.print_exc()


# =====================================================
# MAIN LOOP
# =====================================================
def run_menu_loop():
    first_run = True
    while True:
        if first_run:
            print_banner()
            print_header()
            first_run = False
        else:
            console.clear()
            print_header()

        show_menu()

        try:
            choice = Prompt.ask(
                "\n[bold cyan]👉 Enter your choice[/bold cyan]",
                choices=["0", "1", "2", "3"],
                default="0",
            )
        except (KeyboardInterrupt, EOFError):
            choice = "0"

        if choice == "0":
            action_exit()
            break
        elif choice == "1":
            try:
                action_post_processing()
            except Exception as e:
                console.print(Panel.fit(
                    f"[bold red]❌ Error:[/bold red] {e}",
                    border_style="red",
                ))
                traceback.print_exc()
        elif choice == "2":
            try:
                action_find_best_model()
            except Exception as e:
                console.print(Panel.fit(
                    f"[bold red]❌ Error:[/bold red] {e}",
                    border_style="red",
                ))
                traceback.print_exc()
        elif choice == "3":
            try:
                action_final_fine_tune()
            except Exception as e:
                console.print(Panel.fit(
                    f"[bold red]❌ Error:[/bold red] {e}",
                    border_style="red",
                ))
                traceback.print_exc()

        console.print()
        try:
            Prompt.ask("[dim]Press Enter to continue[/dim]", default="")
        except (KeyboardInterrupt, EOFError):
            break


# =====================================================
# TYPER COMMANDS
# =====================================================
@app.command("menu")
def cmd_menu():
    """Run the interactive menu loop."""
    run_menu_loop()


@app.command("find-best")
def cmd_find_best():
    """Non-interactive: find and copy the best model."""
    action_find_best_model()


@app.command("post-processing")
def cmd_post_processing():
    """Non-interactive: run postProcessingAlgorithms.py."""
    action_post_processing()


def main():
    """Entry point — run the interactive menu by default."""
    run_menu_loop()


if __name__ == "__main__":
    main()