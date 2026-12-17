"""Repository paths and import bootstrap for explore_10.12 entry scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # explore_10.12/
ROOT = HERE.parent  # repository root
OUTPUTS = HERE / "outputs"
RUNS = OUTPUTS / "runs"
CONFIGS = HERE / "configs"
REPORTS = HERE / "reports"
MANIFEST = HERE / "manifest.json"
ORDERS_FILE = HERE / "orders.json"
ARCHIVED_SUPPLEMENTARY = ROOT / "results" / "supplementary"
ARCHIVED_PRIMARY = ROOT / "results" / "primary"
ARCHIVED_DIAGNOSTICS = ROOT / "results" / "diagnostics"
# The benchmark directory uses the lowercase dataset name in the frozen manifest.
_DATA_DIR = ROOT / "data"
_DATA_MANIFEST = _DATA_DIR / "manifest.json"
DATA_ROOT = (_DATA_DIR / json.loads(_DATA_MANIFEST.read_text(encoding="utf-8"))["dataset"].lower()
             if _DATA_MANIFEST.is_file() else _DATA_DIR)


def bootstrap() -> None:
    """Make ``sv1012``, ``explore`` and ``bird_stance`` importable."""
    for path in (ROOT / "src", ROOT, HERE):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def relative(path: Path) -> str:
    """Repository-relative POSIX path for provenance records."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)
