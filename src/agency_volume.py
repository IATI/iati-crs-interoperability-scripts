"""All-reporter CRS↔IATI agency comparison.

Two views, CRS-centred:
1. **Coverage** — per country, how many CRS agencies there are, how many have a matching IATI
   publisher (the "common" agencies), and what share of the country's gross disbursement those
   common agencies carry. The story is that a few official channels carry most of the money.
2. **Matched-activity volume** — on the activity-linked set (same projects), CRS gross disbursement
   vs IATI disbursement. This is an order-of-magnitude comparison, NOT a reconciliation.

Units: CRS ``usd_disbursement`` (CRS_enriched, 2019-2024) is in **USD millions**; IATI
``disbursement_usd`` is in **actual USD**. Everything here is normalised to USD.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CRS_YEARS = (2019, 2024)


def _usd(crs_millions: float) -> float:
    """CRS ``usd_disbursement`` (USD millions) -> USD."""
    return float(crs_millions) * 1e6


# --- pure helpers (unit-tested) -------------------------------------------

def coverage_by_country(agency_disb: pd.DataFrame, matched: pd.DataFrame) -> pd.DataFrame:
    """Per-country disbursement coverage by the common (matched) agencies.

    ``agency_disb``: one row per CRS agency — country, agency, crs_disb_usd.
    ``matched``: country, crs_agency — the matched agency names (may repeat under many-to-one,
    where several IATI orgs map to one CRS agency; de-duplicated here so coverage never exceeds 100%).
    Returns: country, crs_agencies, common_agencies, total_disb_usd, common_disb_usd,
    common_disb_coverage_pct.
    """
    matched_set = matched.dropna(subset=["country", "crs_agency"]).drop_duplicates(["country", "crs_agency"])
    rows = []
    for country, g in agency_disb.groupby("country"):
        common_names = set(matched_set[matched_set.country == country].crs_agency)
        common = g[g.agency.isin(common_names)]
        tot = float(g.crs_disb_usd.sum())
        com = float(common.crs_disb_usd.sum())
        rows.append({"country": country,
                     "crs_agencies": int(g.agency.nunique()),
                     "common_agencies": int(common.agency.nunique()),
                     "total_disb_usd": tot, "common_disb_usd": com,
                     "common_disb_coverage_pct": (100.0 * com / tot) if tot else 0.0})
    return pd.DataFrame(rows)


def matched_volume_pure(iati_linked: pd.DataFrame, crs_matched: pd.DataFrame) -> pd.DataFrame:
    """CRS vs IATI gross disbursement totals per country, on the matched (linked) set.

    ``iati_linked``: crs_donor_name, disbursement_usd (one row per linked IATI activity).
    ``crs_matched``: crs_donor_name, crs_disb_usd (one row per matched CRS record).
    """
    a = iati_linked.groupby("crs_donor_name").disbursement_usd.sum().rename("iati_disb_usd")
    c = crs_matched.groupby("crs_donor_name").crs_disb_usd.sum().rename("crs_disb_usd")
    out = pd.concat([c, a], axis=1).reset_index().rename(columns={"crs_donor_name": "country"})
    out["iati_over_crs"] = out.iati_disb_usd / out.crs_disb_usd.replace(0, float("nan"))
    return out


# --- IO wrappers ----------------------------------------------------------

def agency_disbursement(proc) -> pd.DataFrame:
    """Per (country, CRS agency): gross disbursement (USD) and distinct project count, 2019-2024."""
    proc = Path(proc)
    crs = pd.read_parquet(proc / "CRS_enriched.parquet",
                          columns=["donor_name", "agency_name", "crs_id", "year", "usd_disbursement"])
    crs = crs[crs.year.between(*CRS_YEARS)]
    g = (crs.groupby(["donor_name", "agency_name"], dropna=False)
         .agg(crs_disb_m=("usd_disbursement", "sum"), crs_projects=("crs_id", "nunique"))
         .reset_index().rename(columns={"donor_name": "country", "agency_name": "agency"}))
    g["crs_disb_usd"] = g.crs_disb_m * 1e6
    return g[["country", "agency", "crs_disb_usd", "crs_projects"]]


def coverage_table(proc, crosswalk_path) -> pd.DataFrame:
    """Join matched agencies (crosswalk decision=='matched') to per-agency CRS disbursement;
    sorted by total CRS disbursement (largest reporters first)."""
    xw = pd.read_csv(crosswalk_path)
    matched = xw[xw.decision == "matched"][["country", "crs_agency"]].dropna()
    cov = coverage_by_country(agency_disbursement(proc), matched)
    return cov.sort_values("total_disb_usd", ascending=False).reset_index(drop=True)


def matched_activity_volume(proc, donors=None) -> pd.DataFrame:
    """CRS vs IATI gross disbursement on the activity-linked set (same projects), per country (USD)."""
    from src.handshake import compute_links
    from src.matched_enrichment import matched_crs_records
    proc = Path(proc)
    hl = compute_links(proc)
    linked = set(hl[hl.linked].iati_identifier)
    ia = (pd.read_parquet(proc / "IATI_activities.parquet",
                          columns=["iati_identifier", "crs_donor_name", "disbursement_usd"])
          .drop_duplicates("iati_identifier"))
    ia = ia[ia.iati_identifier.isin(linked)]
    if donors is None:
        donors = sorted(ia.crs_donor_name.dropna().unique())
    mcr = matched_crs_records(proc, donors).rename(columns={"crs_donor_name": "donor_name"})
    mcr["crs_id"] = mcr.crs_id.astype(str)
    crs = pd.read_parquet(proc / "CRS_enriched.parquet",
                          columns=["donor_name", "crs_id", "year", "usd_disbursement"])
    crs = crs[crs.year.between(*CRS_YEARS)].copy()
    crs["crs_id"] = crs.crs_id.astype(str)
    crs_m = (crs.merge(mcr, on=["donor_name", "crs_id"])
             .groupby("donor_name").usd_disbursement.sum().mul(1e6)
             .rename("crs_disb_usd").reset_index().rename(columns={"donor_name": "crs_donor_name"}))
    out = matched_volume_pure(ia[ia.crs_donor_name.isin(donors)], crs_m)
    return out.sort_values("crs_disb_usd", ascending=False).reset_index(drop=True)
