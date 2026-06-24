"""Comprehensive CRS↔IATI identifier handshake.

The link operates through two identifier mechanisms:

1. **Explicit CRS identifier** — a reporter publishes the CRS id in IATI's `other-identifier`
   (type A2), which resolves to the CRS ``crs_id``.
2. **Shared donor project number** — both systems independently carry the donor's own project
   number (the CRS ``project_number`` and the IATI activity identifier / ``other-identifier``
   A1). These match without any explicit cross-reference.

Mechanism (2) is what links reporters such as Germany (BMZ publishes its project number, not a
CRS id) — which a CRS-id-only count misses. This module combines the resolved links from the
existing pipeline with a direct, donor-scoped project-number/crs-id match so both mechanisms are
counted, and flags which mechanism applies to each activity.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _keys(df, donor_col, id_col, minlen=5):
    s = df[[donor_col, id_col]].dropna()
    v = s[id_col].astype(str).str.strip()
    m = v.str.len() >= minlen
    return set(zip(s[donor_col][m], v[m]))


def _clean_year(v):
    try:
        v = int(float(v))
    except (TypeError, ValueError):
        return None
    return v if 1990 <= v <= 2027 else None


def compute_links(proc) -> pd.DataFrame:
    """Return one row per attributed IATI activity with handshake flags:
    ``iati_identifier, crs_donor_name, linked, via_crsid, via_projnum``.

    CRS-id matches (exact, globally specific) are accepted directly. Project-number
    matches — where a donor-internal number could in principle collide — are accepted
    only when **corroborated** by agreement on recipient country or reporting year (±1)
    with the CRS record carrying that number, mirroring the existing pipeline's L2 rule.
    """
    proc = Path(proc)
    crs = pd.read_parquet(proc / "CRS_enriched.parquet",
                          columns=["donor_name", "crs_id", "crs_id_clean", "project_number",
                                   "recipient_iso2", "year"])
    crsid_keys = _keys(crs, "donor_name", "crs_id") | _keys(crs, "donor_name", "crs_id_clean")
    # Project-number representatives: recipient + year sets, for corroboration.
    crs = crs.assign(pn=crs.project_number.astype(str).str.strip())
    cpn = crs[crs.pn.str.len() >= 5]
    proj_rep = {}
    for (d, p), g in cpn.groupby(["donor_name", "pn"]):
        proj_rep[(d, p)] = (set(g.recipient_iso2.dropna()),
                            set(int(y) for y in g.year.dropna()))

    act = pd.read_parquet(proc / "IATI_activities.parquet",
                          columns=["iati_identifier", "crs_donor_name", "internal_project_id",
                                   "primary_recipient_country", "start_year"])
    act = act[act.crs_donor_name.notna() & (act.crs_donor_name.astype(str) != "")].copy()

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

    dc = list(zip(cand.crs_donor_name, cand.c))
    cand["hit_crsid"] = [k in crsid_keys for k in dc]

    def _proj_confirmed(d, c, recip, sy):
        rep = proj_rep.get((d, c))
        if rep is None:
            return False
        recips, years = rep
        if pd.notna(recip) and recip in recips:
            return True
        iy = _clean_year(sy)
        return iy is not None and any(abs(iy - y) <= 1 for y in years)

    cand["hit_proj"] = [_proj_confirmed(d, c, r, s) for d, c, r, s in
                        zip(cand.crs_donor_name, cand.c, cand.primary_recipient_country, cand.start_year)]
    via_crsid = set(cand[cand.hit_crsid].iati_identifier)
    via_proj = set(cand[cand.hit_proj].iati_identifier)

    # Fold in the existing pipeline's resolved links (it parses crs-id candidates we do not
    # fully replicate, e.g. for the Netherlands); attribute them to the CRS-id mechanism.
    links_path = proc / "crs_iati_links_all.parquet"
    if links_path.exists():
        links = pd.read_parquet(links_path, columns=["iati_identifier", "matched_layer"])
        prior = set(links[links.matched_layer.isin(["L1", "L2"])].iati_identifier)
        via_crsid |= (prior & set(act.iati_identifier))

    act["via_crsid"] = act.iati_identifier.isin(via_crsid)
    act["via_projnum"] = act.iati_identifier.isin(via_proj)
    act["linked"] = act.via_crsid | act.via_projnum
    return act[["iati_identifier", "crs_donor_name", "linked", "via_crsid", "via_projnum"]]
