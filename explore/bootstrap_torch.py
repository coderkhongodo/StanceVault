"""Install the pinned CUDA wheel before importing training dependencies."""
from __future__ import annotations

import importlib
import subprocess
import sys
from typing import Callable


def ensure_torch(
    import_module: Callable = importlib.import_module,
    install: Callable = subprocess.check_call,
    python_version: tuple = sys.version_info,
) -> bool:
    if not (3, 10) <= tuple(python_version[:2]) < (3, 13):
        raise SystemExit("This project requires Python 3.10-3.12; create that environment first.")
    try:
        torch = import_module("torch")
        compatible = (torch.__version__.split("+")[0] == "2.6.0"
                      and torch.version.cuda == "12.4")
    except (ImportError, OSError):
        compatible = False
    if compatible:
        print("Keeping installed PyTorch 2.6.0 CUDA 12.4 wheel.", flush=True)
        return False
    print("Installing PyTorch 2.6.0 CUDA 12.4 before GPU validation...", flush=True)
    install([
        sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall",
        "torch==2.6.0", "--index-url", "https://download.pytorch.org/whl/cu124",
    ])
    return True


if __name__ == "__main__":
    ensure_torch()
