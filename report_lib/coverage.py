"""Handshake-A identifier coverage and raw agency presence.

Identifier coverage is computed from the `iati_other_identifiers` long table by
`oi_kind` (crsid=A2, donorref=A1, projref=A9) — NOT from the single
`crs_id_from_iati` column, which only reflects A2 and therefore understates
donors (e.g. Germany) that publish A1 donor references instead.
"""
from __future__ import annotations
import pandas as pd
from . import FOCUS_DONORS

OI_ORDER = ["crsid", "donorref", "projref"]   # A2, A1, A9 roles
PRIORITY = {"crsid": 0, "donorref": 1, "projref": 2}   # A2 beats A1 beats A9


def identifier_coverage(iati: pd.DataFrame, otherids: pd.DataFrame) -> pd.DataFrame:
    """Per donor: share of IATI activities carrying each oi_kind, plus any/none.

    Returns one row per focus donor with columns
    ``donor, activities, crsid, donorref, projref, any, none`` (shares in [0,1]).
    """
    don = iati[["iati_identifier", "crs_donor_name"]].drop_duplicates()
    oid = otherids.merge(don, on="iati_identifier", how="inner")
    rows = []
    for d in FOCUS_DONORS:
        n = int((iati.crs_donor_name == d).sum())
        sub = oid[oid.crs_donor_name == d]
        rec = {"donor": d, "activities": n}
        any_ids: set = set()
        for k in OI_ORDER:
            ids = set(sub[sub.oi_kind == k].iati_identifier)
            rec[k] = len(ids) / n if n else 0.0
            any_ids |= ids
        rec["any"] = len(any_ids) / n if n else 0.0
        rec["none"] = 1 - rec["any"]
        rows.append(rec)
    return pd.DataFrame(rows)


def identifier_mix(iati: pd.DataFrame, otherids: pd.DataFrame) -> pd.DataFrame:
    """Mutually-exclusive best-identifier class per activity (A2>A1>A9>none).

    Unlike :func:`identifier_coverage` (independent shares that may overlap), the
    shares here sum to 1 per donor — suitable for a 100%-stacked bar.
    Columns: ``donor, activities, crsid, donorref, projref, none``.
    """
    don = iati[["iati_identifier", "crs_donor_name"]].drop_duplicates()
    o = otherids.merge(don, on="iati_identifier", how="inner")
    o = o[o.oi_kind.isin(PRIORITY)].copy()
    o["p"] = o.oi_kind.map(PRIORITY)
    best = (o.sort_values("p").groupby("iati_identifier")
            .agg(crs_donor_name=("crs_donor_name", "first"), oi_kind=("oi_kind", "first")))
    rows = []
    for d in FOCUS_DONORS:
        n = int((iati.crs_donor_name == d).sum())
        counts = best[best.crs_donor_name == d].oi_kind.value_counts()
        rec = {"donor": d, "activities": n}
        for k in OI_ORDER:
            rec[k] = int(counts.get(k, 0)) / n if n else 0.0
        rec["none"] = 1 - (rec["crsid"] + rec["donorref"] + rec["projref"])
        rows.append(rec)
    return pd.DataFrame(rows)


def agency_presence(crs: pd.DataFrame, iati: pd.DataFrame) -> pd.DataFrame:
    """Per donor: # distinct CRS agencies vs # distinct IATI publishers (raw, pre-match)."""
    rows = []
    for d in FOCUS_DONORS:
        rows.append({"donor": d,
                     "crs_agencies": crs[crs.donor_name == d].agency_name.nunique(),
                     "iati_publishers": iati[iati.crs_donor_name == d].publisher_folder.nunique()})
    return pd.DataFrame(rows)
