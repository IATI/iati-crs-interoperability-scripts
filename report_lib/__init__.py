"""Analysis library for the IATI and CRS interoperability notebooks."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

FOCUS_DONORS: list[str] = ["Denmark", "Germany", "Netherlands", "United States"]
DONOR_SHORT = {"Denmark": "DK", "Germany": "DE", "Netherlands": "NL", "United States": "US"}

# Report "as of" date (fixed, not now()) for timeliness freshness math.
REPORT_DATE = pd.Timestamp("2026-06-04", tz="UTC")

# Project root = the folder that contains this report_lib package.
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "raw_inputs"          # where the raw CRS.parquet and iati-data live
CACHE_DIR = BASE_DIR / "cache"
FIG_DIR = BASE_DIR / "outputs" / "figures"
TAB_DIR = BASE_DIR / "outputs" / "tables"
DATA_DIR = BASE_DIR / "data" / "processed"
for _d in (CACHE_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)
