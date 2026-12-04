"""Environment & hardware verification script for ML Lab."""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path

CORE_PACKAGES = [
    ("numpy", "Matrix & vector math"),
    ("pandas", "Tabular & time-series data"),
    ("scipy", "Basic statistics & optimization"),
    ("sklearn", "Classic ML reference models"),
    ("matplotlib", "Charts & loss landscape plots"),
    ("yfinance", "Optional ETF price download"),
    ("pytest", "Exercise verification"),
    ("ipykernel", "Jupyter Notebook kernel"),
]

UPCOMING_PACKAGES = [
    ("lightgbm", "Module 2: GBDT"),
    ("torch", "Module 3+: Deep Learning & Transformers (RTX 5080)"),
]


def check_package(mod_name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(mod_name)
        return True, str(getattr(mod, "__version__", "installed"))
    except Exception:
        return False, "not installed"


def check_gpu() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return f"PyTorch CUDA Ready: {name} ({mem_gb:.1f} GB)"
    except Exception:
        pass

    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
            return f"NVIDIA GPU Detected ({out}) — PyTorch CUDA will be installed in Module 3"
        except Exception:
            pass
    return "CPU mode (plenty fast for Modules 0-2)"


def main() -> int:
    print("=" * 66)
    print("ML Lab — Environment Check")
    print("=" * 66)
    print(f"Python    : {sys.version.split()[0]} ({sys.executable})")
    print(f"OS        : {platform.system()} {platform.release()}")
    print(f"GPU       : {check_gpu()}")
    print("-" * 66)
    print("Core Packages (Modules 0-1):")

    all_ok = True
    for pkg, desc in CORE_PACKAGES:
        ok, ver = check_package(pkg)
        if not ok:
            all_ok = False
        print(f"  [{'OK ' if ok else 'MISS'}] {pkg:<12} {ver:<12} | {desc}")

    print("-" * 66)
    print("Upcoming Packages (Modules 2+):")
    for pkg, desc in UPCOMING_PACKAGES:
        ok, ver = check_package(pkg)
        print(f"  [{'OK ' if ok else 'LATER':<5}] {pkg:<12} {ver:<12} | {desc}")

    print("-" * 66)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from mllab.data import make_volatility_dataset

        df = make_volatility_dataset(source="synthetic", verbose=False)
        print(f"[OK ] mllab ready (volatility dataset check: {len(df)} rows)")
    except Exception as exc:
        all_ok = False
        print(f"[ERR] mllab check failed: {exc}")

    print("=" * 66)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
