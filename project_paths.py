"""Portable locations for the standalone project (no parent-repository imports)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
AF_ROOT = ROOT / "datasets" / "af"
EXPORTS = ROOT / "datasets" / "evaluation_exports"
RESULTS = ROOT / "results"
