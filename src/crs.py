"""Load and enrich the CRS parquet.

Enrichment: donor ISO codes + type, recipient ISO/region/income group, agency
type, and a DAC sector code (3-digit) + broad sector group derived from
``purpose_code``/``sector_code`` so CRS aligns with IATI on the sector axis.
"""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq

from . import classification, config

# Only the columns the analysis needs. Projecting these (instead of all 102,
# which include multi-KB long_description text for 6.18M rows) keeps memory sane.
USE_COLS = [
    "year", "donor_code", "donor_name", "agency_code", "agency_name",
    "crs_id", "project_number",
    "recipient_code", "recipient_name", "region_name", "incomegroup_name",
    "flow_code", "flow_name", "finance_t", "aid_t",
    "purpose_code", "purpose_name", "sector_code", "sector_name",
    "channel_code", "channel_name",
    "usd_commitment", "usd_disbursement", "usd_grant_equiv",
    "project_title", "short_description", "long_description",
    "expected_start_date", "completion_date", "commitment_date",
    "gender", "environment", "climate_mitigation", "climate_adaptation",
    # additional DAC policy markers + SDG focus, for the CRS<-IATI enrichment analysis
    "biodiversity", "desertification", "nutrition", "drr", "disability", "rmnch",
    "dig", "trade", "sd_gfocus",
]


def load_crs(recent_only: bool = True) -> pd.DataFrame:
    """Load CRS (projected columns, optionally recent years only) and enrich.

    Uses a pyarrow dataset so only the needed columns/rows are materialised.
    """
    pf = pq.ParquetFile(config.CRS_PARQUET)
    cols = [c for c in USE_COLS if c in pf.schema_arrow.names]
    # Sequential, single-batch-at-a-time read (avoids pyarrow's parallel
    # readahead decompressing several row groups of huge long_description text).
    frames = []
    for batch in pf.iter_batches(batch_size=100_000, columns=cols, use_threads=False):
        df = batch.to_pandas()
        if recent_only:
            df = df[df["year"].between(config.RECENT_START, config.RECENT_END)]
        if len(df):
            frames.append(df)
    crs = pd.concat(frames, ignore_index=True)
    return enrich_crs(crs)


def enrich_crs(crs: pd.DataFrame) -> pd.DataFrame:
    prov = classification.provider_lookup()
    rec = classification.recipient_lookup()
    agencies = classification.agency_lookup()

    # Donor ISO/type (donor_code is int32 in CRS)
    p = prov.copy()
    p["donor_code"] = p["donor_code"].astype("int64")
    crs["donor_code"] = crs["donor_code"].astype("int64")
    crs = crs.merge(p[["donor_code", "donor_iso2", "donor_iso3", "donor_type", "donor_acronym"]],
                    on="donor_code", how="left")

    # Recipient ISO/region/income (recipient_code can be float w/ NaN)
    r = rec.copy()
    r["recipient_code"] = r["recipient_code"].astype("float64")
    crs["recipient_code"] = crs["recipient_code"].astype("float64")
    crs = crs.merge(r[["recipient_code", "recipient_iso2", "recipient_iso3",
                       "recipient_incomegroup", "recipient_region", "SIDS",
                       "LandLocked", "FragileState"]],
                    on="recipient_code", how="left")

    # Agency type. DAC agency codes are reused across donors, so the unique key
    # is (donor_code, agency_code) -- merging on agency_code alone explodes rows.
    a = (agencies[["donor_code", "agency_code", "agency_type_code", "agency_type_name"]]
         .dropna(subset=["agency_code"])
         .drop_duplicates(["donor_code", "agency_code"]).copy())
    a["agency_code"] = a["agency_code"].astype("float64")
    a["donor_code"] = a["donor_code"].astype("int64")
    crs["agency_code"] = crs["agency_code"].astype("float64")
    crs = crs.merge(a, on=["donor_code", "agency_code"], how="left")

    # DAC sector grouping from purpose_code (fall back to sector_code)
    base = crs["purpose_code"].where(crs["purpose_code"].notna(), crs["sector_code"])
    crs["dac_sector3"] = base.map(classification.sector3)
    crs["dac_group"] = base.map(classification.dac_group)

    return crs


def load_crs_full() -> pd.DataFrame:
    """Load CRS (projected, enriched) filtered to config.FULL_YEARS (2000-2024).

    Mirrors ``load_crs`` but keeps the full long-run window the matching analysis
    needs, rather than only the recent years.
    """
    crs = load_crs(recent_only=False)
    lo, hi = config.FULL_YEARS
    return crs[(crs["year"] >= lo) & (crs["year"] <= hi)].copy()


def build_full(force: bool = False):
    """Write ``CRS_enriched_full.parquet`` (2000-2024). Cached unless force=True.

    Adds ``crs_id_clean`` so the schema matches the recent ``CRS_enriched.parquet``.
    """
    out = config.CRS_ENRICHED_FULL
    if out.exists() and not force:
        return out
    from . import crosswalk  # local import avoids any load-time circularity
    crs = load_crs_full()
    crs["crs_id_clean"] = crosswalk.clean_crs_id(crs["crs_id"])
    crs.to_parquet(out, index=False)
    return out
