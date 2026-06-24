"""Matched-set and matched-vs-full enrichment for the four focus donors.

"Matched" follows the document's canonical two-mechanism handshake (``src/handshake.py``):
an IATI activity links to a CRS record when it carries **either** the CRS identification
number (other-identifier type A2) **or** the donor's own project number that both systems
carry independently (corroborated by recipient/year). The project-number route is what links
Germany (BMZ) — so Germany is matched, not zero. Only the United States, which shares neither
identifier, has no matches.

The matched IATI activities come straight from ``handshake.compute_links`` (the single source
of truth for the link), so the figures here can never disagree with the document's headline
handshake numbers. The matched CRS records are the union of the same two routes on the CRS side.

Pure helpers take DataFrames (unit-tested with tiny fixtures); IO wrappers read the parquets.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.handshake import compute_links

FOCUS = ["Denmark", "Germany", "Netherlands", "United States"]
CRS_YEARS = (2019, 2024)

# IATI policy-marker code -> raw-CRS marker column. Code 3 (PD/GG) has no CRS column.
MARKER_CRS_COL = {
    "1": "gender", "2": "environment", "4": "trade", "5": "biodiversity",
    "6": "climate_mitigation", "7": "climate_adaptation", "8": "desertification",
    "9": "rmnch", "10": "drr", "11": "disability", "12": "nutrition",
}
MARKER_LABEL = {
    "1": "Gender", "2": "Environment", "3": "Good governance (PD/GG)", "4": "Trade dev.",
    "5": "Biodiversity", "6": "Climate mitigation", "7": "Climate adaptation",
    "8": "Desertification", "9": "RMNCH", "10": "Disaster risk", "11": "Disability",
    "12": "Nutrition",
}

# IATI-only enrichment field -> output column label.
_ENRICH_FIELDS = {
    "n_documents": "documents", "n_locations": "locations", "n_results": "results",
    "n_transactions": "transactions", "budget_usd": "forward_budget",
}


# --- pure helpers (unit-tested) -------------------------------------------

def _share(df: pd.DataFrame, col: str) -> float:
    """Share of rows where ``col`` is present (> 0); NaN for an empty frame."""
    if len(df) == 0:
        return float("nan")
    return float((df[col].fillna(0) > 0).mean())


def _crs_matched_mask(crs: pd.DataFrame, crsid_keys: set, proj_keys: set) -> pd.Series:
    """Boolean mask of CRS records matched to an IATI activity (same donor).

    ``crs`` has ``donor_name``, ``cid`` (crs_id), ``cidc`` (crs_id_clean), ``pn``
    (project_number). A record matches if its CRS id / clean CRS id is a candidate the IATI
    side carries (``crsid_keys`` — an exact identifier match), OR its project number is a
    **corroborated** project-number candidate (``proj_keys`` — already filtered to matches the
    IATI side confirmed by recipient/year, mirroring ``handshake.compute_links``).
    """
    return pd.Series(
        [(d, a) in crsid_keys or (d, b) in crsid_keys or (d, p) in proj_keys
         for d, a, b, p in zip(crs.donor_name, crs.cid, crs.cidc, crs.pn)],
        index=crs.index,
    )


def _clean_year(v):
    try:
        v = int(float(v))
    except (TypeError, ValueError):
        return None
    return v if 1990 <= v <= 2027 else None


def marker_share_pure(activity_ids, marker_df: pd.DataFrame, code) -> float:
    """Share of ``activity_ids`` that TARGET (significance >= 1) the marker ``code``.

    ``marker_df`` has ``iati_identifier``, ``code``, ``sig`` (numeric).
    """
    if not len(activity_ids):
        return float("nan")
    tgt = set(marker_df[(marker_df.code.astype(str) == str(code)) & (marker_df.sig >= 1)].iati_identifier)
    return float(pd.Index(activity_ids).isin(tgt).mean())


# --- IO wrappers ----------------------------------------------------------

def matched_iati(proc) -> pd.DataFrame:
    """One row per matched IATI activity (CRS-ID OR corroborated project number).

    Columns: ``iati_identifier, crs_donor_name, via_crsid, via_projnum``. Sourced from
    ``handshake.compute_links`` so it equals the document's headline handshake set.
    """
    hl = compute_links(proc)
    return hl[hl.linked][["iati_identifier", "crs_donor_name", "via_crsid", "via_projnum"]].copy()


def _candidate_keys(proc, donors, crs):
    """IATI-carried candidate ids, split into the two routes, mirroring ``handshake.compute_links``.

    Returns ``(crsid_keys, proj_keys)`` — both are sets of ``(donor, id)`` the **IATI side carries**:
    - ``crsid_keys``: every candidate id an IATI activity publishes (other-identifier refs + the
      internal project id, plus the pre-'-' stem; len>=5). A CRS record matches the exact-identifier
      route if its ``crs_id``/``crs_id_clean`` is in this set (i.e. IATI carries that CRS id).
    - ``proj_keys``: the subset of those candidates that equal a CRS ``project_number`` of the same
      donor AND are **corroborated** by recipient or year (±1) against that project's CRS records —
      the same L2 rule the IATI side uses, so the CRS side counts only confirmed project matches.
    """
    proc = Path(proc)
    # CRS project representatives: recipient + year sets, for corroboration.
    cpn = crs[crs.pn.str.len() >= 5]
    proj_rep = {}
    for (d, p), g in cpn.groupby(["donor_name", "pn"]):
        proj_rep[(d, p)] = (set(g.recipient_iso2.dropna()),
                            set(int(y) for y in g.year.dropna()))

    act = pd.read_parquet(proc / "IATI_activities.parquet",
                          columns=["iati_identifier", "crs_donor_name", "internal_project_id",
                                   "primary_recipient_country", "start_year"])
    act = act[act.crs_donor_name.isin(donors)]
    oi = pd.read_parquet(proc / "iati_other_identifiers.parquet", columns=["iati_identifier", "oi_ref"])
    oi = oi.merge(act[["iati_identifier", "crs_donor_name"]], on="iati_identifier")
    cand = pd.concat([
        oi.rename(columns={"oi_ref": "c"})[["iati_identifier", "crs_donor_name", "c"]],
        act.rename(columns={"internal_project_id": "c"})[["iati_identifier", "crs_donor_name", "c"]],
    ]).dropna(subset=["c"])
    cand["c"] = cand["c"].astype(str).str.strip()
    cand = pd.concat([cand, cand.assign(c=cand.c.str.split("-").str[0])]).drop_duplicates()
    cand = cand[cand.c.str.len() >= 5]
    cand = cand.merge(act[["iati_identifier", "primary_recipient_country", "start_year"]],
                      on="iati_identifier", how="left")

    crsid_keys = set(zip(cand.crs_donor_name, cand.c))     # all ids the IATI side carries
    proj_keys = set()
    for d, c, recip, sy in zip(cand.crs_donor_name, cand.c,
                               cand.primary_recipient_country, cand.start_year):
        rep = proj_rep.get((d, c))
        if rep is None:
            continue
        recips, years = rep
        if pd.notna(recip) and recip in recips:
            proj_keys.add((d, c)); continue
        iy = _clean_year(sy)
        if iy is not None and any(abs(iy - y) <= 1 for y in years):
            proj_keys.add((d, c))
    return crsid_keys, proj_keys


def matched_crs_records(proc, donors=FOCUS) -> pd.DataFrame:
    """Distinct matched CRS records per donor: ``crs_donor_name, crs_id``.

    A CRS record is matched via the CRS-id route (exact) or the **corroborated** project-number
    route — the same two-mechanism, recipient/year-corroborated rule the IATI side uses, so the
    two sides describe the same set of confirmed links.
    """
    proc = Path(proc)
    crs = pd.read_parquet(proc / "CRS_enriched.parquet",
                          columns=["donor_name", "crs_id", "crs_id_clean", "project_number",
                                   "recipient_iso2", "year"])
    crs = crs[(crs.donor_name.isin(donors)) & (crs.year.between(*CRS_YEARS))].copy()
    crs["cid"] = crs.crs_id.astype(str).str.strip()
    crs["cidc"] = crs.crs_id_clean.astype(str).str.strip()
    crs["pn"] = crs.project_number.astype(str).str.strip()
    crsid_keys, proj_keys = _candidate_keys(proc, donors, crs)
    crs = crs[_crs_matched_mask(crs, crsid_keys, proj_keys)]
    return (crs[["donor_name", "crs_id"]].drop_duplicates()
            .rename(columns={"donor_name": "crs_donor_name"}).reset_index(drop=True))


def enrichment_table(proc, donors=FOCUS, matched=None) -> pd.DataFrame:
    """Per donor x scope (all|matched): share of activities carrying each IATI-only field."""
    proc = Path(proc)
    cols = list(_ENRICH_FIELDS)
    ia = pd.read_parquet(proc / "IATI_activities.parquet",
                         columns=["iati_identifier", "crs_donor_name"] + cols)
    ia = ia[ia.crs_donor_name.isin(donors)].drop_duplicates("iati_identifier")
    if matched is None:
        matched = set(matched_iati(proc).iati_identifier)
    rows = []
    for d in donors:
        a = ia[ia.crs_donor_name == d]
        m = a[a.iati_identifier.isin(matched)]
        for scope, df in (("all", a), ("matched", m)):
            rec = {"donor": d, "scope": scope, "n": int(len(df))}
            rec.update({label: _share(df, raw) for raw, label in _ENRICH_FIELDS.items()})
            rows.append(rec)
    return pd.DataFrame(rows)


def crs_side_share(proc, crs_raw_path=None, donors=FOCUS, mcr=None) -> pd.DataFrame:
    """Per donor: total CRS records (2019-24), matched CRS records (both routes), share.

    ``crs_raw_path`` is accepted for signature symmetry but unused.
    """
    proc = Path(proc)
    crs = pd.read_parquet(proc / "CRS_enriched.parquet", columns=["donor_name", "crs_id", "year"])
    crs = crs[(crs.donor_name.isin(donors)) & (crs.year.between(*CRS_YEARS))].copy()
    crs["crs_id"] = crs.crs_id.astype(str)
    total = crs.groupby("donor_name").crs_id.nunique()
    if mcr is None:
        mcr = matched_crs_records(proc, donors)
    rows = []
    for d in donors:
        m = mcr[mcr.crs_donor_name == d].crs_id.astype(str).nunique()
        tot = int(total.get(d, 0))
        rows.append({"donor": d, "crs_records": tot, "matched_crs_records": int(m),
                     "share": (m / tot) if tot else float("nan")})
    return pd.DataFrame(rows)


def marker_comparison(proc, crs_raw_path, donors=FOCUS) -> pd.DataFrame:
    """Per donor: CRS-vs-IATI marker *targeting* on the matched set (population-level).

    IATI side = share of matched IATI activities targeting the marker (sig >= 1).
    CRS side  = share of matched CRS records targeting the marker (raw-CRS value >= 1, any row).
    Long form: ``donor, marker, iati_share, crs_share, n_iati, n_crs, crs_coverage``.
    Only donors with a matched set appear (the United States is omitted — handled by the caller).
    """
    proc = Path(proc)
    mi = matched_iati(proc)
    mcr = matched_crs_records(proc, donors)
    enr = pd.read_parquet(proc / "iati_enrichment_fields.parquet",
                          columns=["iati_identifier", "kind", "code", "sig"])
    mk = enr[enr.kind == "marker"][["iati_identifier", "code", "sig"]].copy()
    mk["sig"] = pd.to_numeric(mk["sig"], errors="coerce").fillna(0)
    crs_cols = list(dict.fromkeys(MARKER_CRS_COL.values()))
    crs_raw = pd.read_parquet(crs_raw_path, columns=["donor_name", "crs_id"] + crs_cols)
    crs_raw["crs_id"] = crs_raw.crs_id.astype(str)

    out = []
    for d in donors:
        ia_ids = mi[mi.crs_donor_name == d].iati_identifier.tolist()
        if not ia_ids:
            continue
        crs_ids = set(mcr[mcr.crs_donor_name == d].crs_id.astype(str))
        sub = crs_raw[(crs_raw.donor_name == d) & (crs_raw.crs_id.isin(crs_ids))].copy()
        for c in crs_cols:
            sub[c] = pd.to_numeric(sub[c], errors="coerce").fillna(0) >= 1
        tgt = sub.groupby("crs_id")[crs_cols].max()        # any row of the record targets
        mk_d = mk[mk.iati_identifier.isin(ia_ids)]
        for code, label in MARKER_LABEL.items():
            col = MARKER_CRS_COL.get(code)
            crs_share = float(tgt[col].mean()) if (col and len(tgt)) else float("nan")
            out.append({
                "donor": d, "marker": label,
                "iati_share": marker_share_pure(ia_ids, mk_d, code),
                "crs_share": crs_share, "n_iati": len(ia_ids), "n_crs": len(crs_ids),
                "crs_coverage": (len(tgt) / len(crs_ids)) if crs_ids else float("nan"),
            })
    return pd.DataFrame(out)
