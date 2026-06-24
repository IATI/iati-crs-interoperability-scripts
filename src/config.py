"""Central configuration: paths, constants, focus countries.

Paths are resolved relative to this file so notebooks/scripts work from any cwd.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_inputs"
IATI_DIR = RAW_DIR / "iati-data"
DATASETS_DIR = IATI_DIR / "datasets"

CRS_PARQUET = RAW_DIR / "CRS.parquet"
DEVFI_XLSX = RAW_DIR / "DevFi_Classification.xlsx"
REPORTING_ORGS_JSON = IATI_DIR / "reporting-orgs.json"

DATA_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "outputs" / "figures"
TAB_DIR = BASE_DIR / "outputs" / "tables"

for _d in (DATA_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Processed dataset paths
CRS_ENRICHED = DATA_DIR / "CRS_enriched.parquet"
IATI_ACTIVITIES = DATA_DIR / "IATI_activities.parquet"   # the merged single IATI file (requests line 1)
IATI_TRANSACTIONS = DATA_DIR / "IATI_transactions.parquet"

# --- Analysis constants ----------------------------------------------------
# "last 3-5 years" comparison window. CRS data ends in 2024.
RECENT_START = 2019
RECENT_END = 2024
RECENT_YEARS = (RECENT_START, RECENT_END)

FOCUS_COUNTRIES = ["Germany", "Denmark", "Netherlands"]

# Consistent colours across all figures
COLOR_CRS = "#2196F3"
COLOR_IATI = "#FF9800"

# --- Deep matching analysis (2000-2024) additions --------------------------
FULL_YEARS = (2000, 2024)

# Alias so the matching-pipeline modules can use a self-documenting name.
IATI_DATASETS_DIR = DATASETS_DIR

# New processed artifacts for project-level matching
IATI_OTHER_IDS = DATA_DIR / "iati_other_identifiers.parquet"
CRS_ENRICHED_FULL = DATA_DIR / "CRS_enriched_full.parquet"
LINKS_FOCUS = DATA_DIR / "crs_iati_links_focus.parquet"
LINKS_ALL = DATA_DIR / "crs_iati_links_all.parquet"

# Matching parameters
L3_SCORE_ACCEPT = 3          # accept threshold for flexible-parse layer (L3)
L3_SCORE_HIGH = 4            # high-confidence band for L3
L4_SIM_ACCEPT = 0.60        # cosine accept threshold (L4)
L4_SIM_HIGH = 0.75          # cosine high-confidence band (L4)
L4_MIN_TEXT_LEN = 15        # skip near-empty text blobs in the semantic layer
L4_MAX_CANDIDATES = 400     # per-block CRS candidate cap for cost control
# L3: donors with <= this many distinct project numbers get the full both-direction
# substring scan (better recall); larger tables (e.g. USA ~350k) use O(1) dict lookups.
L3_FULL_SCAN_MAX = 40000

# --- Enrichment analysis (notebooks 12-13) ---------------------------------
IATI_ENRICH_FIELDS = DATA_DIR / "iati_enrichment_fields.parquet"

# OECD-DAC PolicyMarker codelist (IATI <policy-marker vocabulary="1"> codes), mapped
# to the equivalent CRS marker column so IATI and CRS markers compare 1:1.
POLICY_MARKERS = {
    "1":  ("Gender Equality", "gender"),
    "2":  ("Aid to Environment", "environment"),
    "3":  ("PD/Good Governance", None),
    "4":  ("Trade Development", "trade"),
    "5":  ("Biodiversity", "biodiversity"),
    "6":  ("Climate Mitigation", "climate_mitigation"),
    "7":  ("Climate Adaptation", "climate_adaptation"),
    "8":  ("Desertification", "desertification"),
    "9":  ("RMNCH", "rmnch"),
    "10": ("Disaster Risk Reduction", "drr"),
    "11": ("Disability", "disability"),
    "12": ("Nutrition", "nutrition"),
}
