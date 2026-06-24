"""Read the big parquets once, slice to FOCUS_DONORS, cache small per-donor frames.

Notebooks 01–05 load from the cache so they iterate in seconds rather than
re-reading ~700 MB of parquet each time.
"""
from __future__ import annotations
import pandas as pd
from . import FOCUS_DONORS, CACHE_DIR, DATA_DIR

CRS_COLS = ["year", "donor_name", "agency_code", "agency_name", "crs_id", "project_number",
            "recipient_name", "purpose_code", "sector_name", "channel_code", "usd_commitment",
            "usd_disbursement", "project_title", "short_description", "long_description",
            "expected_start_date", "completion_date", "commitment_date"]
IATI_COLS = ["iati_identifier", "reporting_org_ref", "reporting_org_name", "reporting_org_type",
             "title", "description", "primary_recipient_country", "sector_codes",
             "crs_id_from_iati", "crs_id_matched", "publisher_folder", "crs_donor_name",
             "crs_agency_name", "crs_agency_code", "budget_usd", "commitment_usd",
             "disbursement_usd", "start_year", "n_transactions", "n_results", "n_indicators",
             "n_documents", "n_locations", "n_related_activities", "n_participating_orgs",
             "last_updated"]


def clamp_year(s: pd.Series, lo: int = 2000, hi: int = 2026) -> pd.Series:
    """Coerce to numeric and null out implausible years (IATI has 1016, 9999, …)."""
    y = pd.to_numeric(s, errors="coerce")
    return y.where((y >= lo) & (y <= hi))


def build_focus_cache(force: bool = False) -> dict[str, int]:
    """Build cache/{crs,iati,otherids,enrich}_focus.parquet. Returns row counts."""
    out: dict[str, int] = {}

    crs = pd.read_parquet(DATA_DIR / "CRS_enriched.parquet", columns=CRS_COLS)
    crs = crs[crs.donor_name.isin(FOCUS_DONORS)].copy()
    crs.to_parquet(CACHE_DIR / "crs_focus.parquet")
    out["crs"] = len(crs)

    iati = pd.read_parquet(DATA_DIR / "IATI_activities.parquet", columns=IATI_COLS)
    iati = iati[iati.crs_donor_name.isin(FOCUS_DONORS)].copy()
    # One row per activity: an activity re-published by several folders appears as duplicate
    # iati_identifier rows; keep the first so every per-activity share uses a distinct-activity
    # denominator (avoids the rows-vs-distinct denominator inflation, esp. for the Netherlands).
    iati = iati.drop_duplicates("iati_identifier")
    iati["start_year_clamped"] = clamp_year(iati["start_year"])
    iati.to_parquet(CACHE_DIR / "iati_focus.parquet")
    out["iati"] = len(iati)
    ids = set(iati.iati_identifier)

    oid = pd.read_parquet(DATA_DIR / "iati_other_identifiers.parquet")
    oid = oid[oid.iati_identifier.isin(ids)].copy()
    oid.to_parquet(CACHE_DIR / "otherids_focus.parquet")
    out["otherids"] = len(oid)

    enr = pd.read_parquet(DATA_DIR / "iati_enrichment_fields.parquet")
    enr = enr[enr.iati_identifier.isin(ids)].copy()
    enr.to_parquet(CACHE_DIR / "enrich_focus.parquet")
    out["enrich"] = len(enr)
    return out


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(CACHE_DIR / f"{name}_focus.parquet")


def load_crs() -> pd.DataFrame:      return load("crs")
def load_iati() -> pd.DataFrame:     return load("iati")
def load_otherids() -> pd.DataFrame: return load("otherids")
def load_enrich() -> pd.DataFrame:   return load("enrich")
