"""Country-wise agency reconciliation → auditable crosswalk CSVs.

Wraps the 4-layer matcher in `src/agency_match_v2.py` and emits, per donor, a
single crosswalk table (matched + CRS-only + IATI-only) plus a residual view of
unmatched names for manual review.
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from src import agency_match_v2 as M          # noqa: E402
from . import FOCUS_DONORS, TAB_DIR           # noqa: E402

CROSSWALK_COLS = ["country", "decision", "matched_layer", "match_score",
                  "crs_agency", "iati_reporter_name", "iati_publisher",
                  "crs_projects", "iati_activities"]


def build_crosswalk(crs: pd.DataFrame, iati: pd.DataFrame, donor: str,
                    names: dict | None = None) -> dict[str, pd.DataFrame]:
    """Return {'common','crs_only','iati_only','summary'} for one donor and write
    outputs/tables/agency_crosswalk_<donor>.csv (the union, with a decision column)."""
    sets = M.agency_sets(crs, iati, donor, names or {})
    common = sets["common"].assign(decision="matched")
    crs_only = sets["crs_only"].rename(columns={"agency_name": "crs_agency"}).assign(decision="crs_only")
    iati_only = sets["iati_only"].rename(
        columns={"display_name": "iati_reporter_name", "publisher_folder": "iati_publisher"}
    ).assign(decision="iati_only")
    cw = pd.concat([common, crs_only, iati_only], ignore_index=True)
    for c in CROSSWALK_COLS:
        if c not in cw:
            cw[c] = pd.NA
    safe = donor.replace(" ", "_")
    cw[CROSSWALK_COLS].to_csv(TAB_DIR / f"agency_crosswalk_{safe}.csv", index=False)
    return sets


def residual_names(crs: pd.DataFrame, iati: pd.DataFrame, donor: str) -> pd.DataFrame:
    """Unmatched names on both sides, for manual review."""
    sets = M.agency_sets(crs, iati, donor, {})
    a = (sets["crs_only"][["agency_name", "crs_projects"]]
         .rename(columns={"agency_name": "name", "crs_projects": "n"}).assign(side="CRS"))
    b = (sets["iati_only"][["display_name", "iati_activities"]]
         .rename(columns={"display_name": "name", "iati_activities": "n"}).assign(side="IATI"))
    return pd.concat([a, b], ignore_index=True).sort_values(["side", "n"], ascending=[True, False])
