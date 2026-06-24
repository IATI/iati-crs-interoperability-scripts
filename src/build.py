"""Orchestrate building all processed datasets from the raw inputs.

Memory-bounded: IATI is parsed in batches, each batch is processed + coerced to a
fixed schema and written as a parquet part-file, then parts are stream-combined
into single ``IATI_activities.parquet`` / ``IATI_transactions.parquet`` files.
Reused by both the build script and notebook 01 so there is a single source of truth.
"""
from __future__ import annotations

import shutil

import pandas as pd

from . import classification, config, crosswalk, crs as crs_mod, iati_otherids, iati_parse, matching

# ---- Fixed output schemas (guarantee identical part-file schemas) -----------
_ACT_STR = [
    "iati_identifier", "reporting_org_ref", "reporting_org_type", "reporting_org_name",
    "title", "description", "description_general", "start_planned", "start_actual",
    "status_code", "recipient_countries", "primary_recipient_country", "recipient_regions",
    "sector_codes", "primary_sector", "default_currency", "default_flow_type",
    "default_finance_type", "collaboration_type", "humanitarian", "funding_org_ref",
    "extending_org_ref", "implementing_org_ref", "crs_id_from_iati", "internal_project_id",
    "publisher_folder", "source_file", "hq_country", "crs_donor_name", "crs_donor_iso3",
    "crs_agency_name", "dac_group",
]
_ACT_FLOAT = ["budget_usd", "budget_native", "commitment_usd", "disbursement_usd",
              "crs_donor_code", "crs_agency_code", "dac_sector3", "start_year"]
_ACT_INT = ["n_transactions", "n_results", "n_indicators", "n_documents",
            "n_locations", "n_related_activities", "n_participating_orgs"]
_ACT_BOOL = ["budget_conv_ok", "crs_id_matched"]
_ACT_DT = ["start_date", "end_date", "last_updated"]
_ACT_COLS = _ACT_STR + _ACT_FLOAT + _ACT_INT + _ACT_BOOL + _ACT_DT

_TXN_STR = ["iati_identifier", "reporting_org_ref", "transaction_type", "currency",
            "transaction_date", "publisher_folder"]
_TXN_FLOAT = ["value_native", "value_usd", "transaction_year"]
_TXN_COLS = _TXN_STR + _TXN_FLOAT


def _coerce(df, str_cols, float_cols, cols, int_cols=(), bool_cols=(), dt_cols=()):
    df = df.reindex(columns=cols)
    for c in str_cols:
        df[c] = df[c].astype("string")
    for c in float_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in int_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype("int64")
    for c in bool_cols:
        df[c] = df[c].fillna(False).astype("bool")
    for c in dt_cols:
        # microsecond unit keeps all part-files on one schema (parquet can't
        # losslessly downcast nanosecond timestamps when combining).
        df[c] = pd.to_datetime(df[c], errors="coerce", utc=True).dt.as_unit("us")
    return df


# ---- Builders --------------------------------------------------------------
def build_classification() -> dict:
    return classification.save_classification_tables()


def build_crs() -> pd.DataFrame:
    crs = crs_mod.load_crs(recent_only=True)
    crs["crs_id_clean"] = crosswalk.clean_crs_id(crs["crs_id"])
    crs.to_parquet(config.CRS_ENRICHED, index=False)
    return crs


def _process_acts_batch(acts: pd.DataFrame, crs_id_set: set) -> pd.DataFrame:
    acts = crosswalk.add_crs_mapping(acts)
    acts["crs_id_matched"] = acts["crs_id_from_iati"].isin(crs_id_set)
    for col in ("start_date", "end_date", "last_updated"):
        acts[col] = pd.to_datetime(acts[col], errors="coerce", utc=True)
    acts["start_year"] = acts["start_date"].dt.year
    prim = pd.to_numeric(acts["primary_sector"], errors="coerce")
    acts["dac_sector3"] = prim.map(classification.sector3)
    acts["dac_group"] = prim.map(classification.dac_group)
    return _coerce(acts, _ACT_STR, _ACT_FLOAT, _ACT_COLS,
                   int_cols=_ACT_INT, bool_cols=_ACT_BOOL, dt_cols=_ACT_DT)


def build_iati(force: bool = False) -> tuple[pd.DataFrame, int]:
    if (not force and config.IATI_ACTIVITIES.exists()
            and config.IATI_TRANSACTIONS.exists()):
        acts = pd.read_parquet(config.IATI_ACTIVITIES)
        n_txns = pd.read_parquet(config.IATI_TRANSACTIONS, columns=["value_native"]).shape[0]
        return acts, n_txns

    act_parts = config.DATA_DIR / "_act_parts"
    txn_parts = config.DATA_DIR / "_txn_parts"
    for d in (act_parts, txn_parts):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    # Preload the full CRS crs_id set once for A2 matching (all years).
    ids = pd.read_parquet(config.CRS_PARQUET, columns=["crs_id"])["crs_id"]
    crs_id_set = set(crosswalk.clean_crs_id(ids).dropna().unique())
    del ids

    part = 0
    for acts_b, txns_b in iati_parse.stream_parse_batches():
        if len(acts_b):
            pa = _process_acts_batch(acts_b, crs_id_set)
            pa.to_parquet(act_parts / f"p{part:04d}.parquet", index=False)
        if len(txns_b):
            pt = _coerce(txns_b, _TXN_STR, _TXN_FLOAT, _TXN_COLS)
            pt.to_parquet(txn_parts / f"p{part:04d}.parquet", index=False)
        part += 1

    iati_parse.combine_parquet_parts(act_parts, config.IATI_ACTIVITIES)
    n_txns = iati_parse.combine_parquet_parts(txn_parts, config.IATI_TRANSACTIONS)
    shutil.rmtree(act_parts)
    shutil.rmtree(txn_parts)

    acts = pd.read_parquet(config.IATI_ACTIVITIES)
    return acts, n_txns


def write_audit_tables(acts: pd.DataFrame) -> None:
    country = (acts.groupby(["hq_country", "crs_donor_name"], dropna=False)
               .size().reset_index(name="n_activities")
               .sort_values("n_activities", ascending=False))
    country.to_csv(config.TAB_DIR / "crosswalk_country.csv", index=False)

    agency = (acts[acts["crs_donor_name"].notna()]
              .groupby(["crs_donor_name", "publisher_folder", "crs_agency_name"], dropna=False)
              .size().reset_index(name="n_activities")
              .sort_values(["crs_donor_name", "n_activities"], ascending=[True, False]))
    agency.to_csv(config.TAB_DIR / "crosswalk_agency.csv", index=False)


def build_all(force_iati: bool = False) -> dict:
    cls_counts = build_classification()
    crs = build_crs()
    acts, n_txns = build_iati(force=force_iati)
    write_audit_tables(acts)

    return {
        "classification_rows": cls_counts,
        "crs_rows": len(crs),
        "crs_years": (int(crs["year"].min()), int(crs["year"].max())),
        "crs_donors": int(crs["donor_name"].nunique()),
        "crs_agencies": int(crs["agency_name"].nunique()),
        "iati_activities": len(acts),
        "iati_transactions": int(n_txns),
        "iati_publishers": int(acts["publisher_folder"].nunique()),
        "iati_donor_match_rate": round(float(acts["crs_donor_name"].notna().mean()), 3),
        "iati_agency_match_rate": round(float(acts["crs_agency_name"].notna().mean()), 3),
        "iati_with_a2_crsid": int(acts["crs_id_from_iati"].notna().sum()),
        "iati_a2_matched": int(acts["crs_id_matched"].sum()),
        "iati_budget_usd_coverage": round(float(acts["budget_usd"].notna().mean()), 3),
    }


# ---- Deep-matching artifact builders ---------------------------------------
def build_other_identifiers(force: bool = False):
    """Scan IATI XML -> ``iati_other_identifiers.parquet``. Cached unless force.

    Returns (out_path, n_rows); n_rows is None when served from cache.
    """
    out = config.IATI_OTHER_IDS
    if out.exists() and not force:
        return out, None
    n = iati_otherids.build()
    return out, n


def build_crs_full(force: bool = False):
    """Build ``CRS_enriched_full.parquet`` (2000-2024)."""
    return crs_mod.build_full(force=force)


def build_enrichment_fields(force: bool = False):
    """Scan IATI XML -> ``iati_enrichment_fields.parquet`` (markers/SDG/docs/sectors).

    Returns (out_path, n_rows); n_rows is None when served from cache.
    """
    from . import iati_enrich_scan
    out = config.IATI_ENRICH_FIELDS
    if out.exists() and not force:
        return out, None
    n = iati_enrich_scan.build()
    return out, n


def attach_other_ids(iati: pd.DataFrame, piv: pd.DataFrame) -> pd.DataFrame:
    """Left-join pivoted candidate lists onto IATI activities; fill missing with []."""
    out = iati.merge(piv, on="iati_identifier", how="left")
    for col in ("crsid_candidates", "donorref_candidates", "projref_candidates"):
        if col not in out:
            out[col] = pd.Series([[]] * len(out))
        out[col] = out[col].apply(lambda v: v if isinstance(v, list) else [])
    return out


def _iati_for_matching() -> pd.DataFrame:
    cols = ["iati_identifier", "crs_donor_code", "primary_recipient_country",
            "start_year", "dac_group", "title", "description", "commitment_usd"]
    iati = pd.read_parquet(config.IATI_ACTIVITIES, columns=cols)
    oi = pd.read_parquet(config.IATI_OTHER_IDS)
    piv = iati_otherids.pivot_other_ids(oi)
    return attach_other_ids(iati, piv)


def _crs_for_matching() -> pd.DataFrame:
    cols = ["crs_id", "donor_code", "donor_name", "project_number", "recipient_iso2",
            "year", "dac_group", "usd_commitment", "project_title",
            "short_description", "long_description"]
    return pd.read_parquet(config.CRS_ENRICHED_FULL, columns=cols)


def build_links(scope: str = "focus", force: bool = False, verbose: bool = True):
    """Run the matching pipeline. scope='focus' (DE/DK/NL) or 'all'. Cached unless force."""
    out = config.LINKS_FOCUS if scope == "focus" else config.LINKS_ALL
    if out.exists() and not force:
        return out
    iati = _iati_for_matching()
    crs = _crs_for_matching()
    if scope == "focus":
        crs = crs[crs["donor_name"].isin(config.FOCUS_COUNTRIES)]
        focus_codes = set(crs["donor_code"].unique())
        iati = iati[iati["crs_donor_code"].isin(focus_codes)]
    links = matching.run_pipeline(iati, crs, verbose=verbose)
    links.to_parquet(out, index=False)
    return out


if __name__ == "__main__":
    import json
    import time

    t0 = time.time()
    s = build_all(force_iati=True)
    s["elapsed_sec"] = round(time.time() - t0, 1)
    print(json.dumps(s, indent=2, default=str))
