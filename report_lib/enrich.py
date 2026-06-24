"""IATI enrichment coverage (SDGs, policy markers, documents, geocoding) per donor.

Reads the long `iati_enrichment_fields` table (kind ∈ {marker, doc_cat, sector1,
sdg_goal, sdg_target}) joined to the focus IATI activities.
"""
from __future__ import annotations
import pandas as pd
from . import FOCUS_DONORS

# IATI DocumentCategory codelist (most common codes).
DOC_CAT_LABELS = {
    "A01": "Impact appraisal", "A02": "Objectives", "A03": "Beneficiaries",
    "A04": "Conditions", "A05": "Budget", "A06": "Contract summary",
    "A07": "Review / evaluation", "A08": "Results", "A09": "MoU", "A10": "Tender",
    "A11": "Contract", "A12": "Activity web page",
    "B01": "Annual report", "B02": "Institutional strategy", "B03": "Country strategy",
    "B06": "Institutional audit", "B12": "Org. web page",
}
# IATI PolicyMarker vocabulary 1 (Rio markers + others).
MARKER_LABELS = {
    "1": "Gender", "2": "Environment", "3": "Good governance", "4": "Trade dev.",
    "5": "Biodiversity", "6": "Climate mitigation", "7": "Climate adaptation",
    "8": "Desertification", "9": "RMNCH", "10": "Disaster risk", "11": "Disability",
    "12": "Nutrition",
}


def _ids_by_donor(iati: pd.DataFrame) -> pd.DataFrame:
    return iati[["iati_identifier", "crs_donor_name"]].drop_duplicates()


def enrichment_coverage(iati: pd.DataFrame, enrich: pd.DataFrame) -> pd.DataFrame:
    """Per donor: share of activities with ≥1 SDG goal, any policy marker, any
    document, and a sub-national location (geocoding). Shares in [0,1]."""
    don = _ids_by_donor(iati)
    e = enrich.merge(don, on="iati_identifier", how="inner")
    rows = []
    for d in FOCUS_DONORS:
        n = int((iati.crs_donor_name == d).sum())
        sub = e[e.crs_donor_name == d]

        def share(kind):
            return sub[sub.kind == kind].iati_identifier.nunique() / n if n else 0.0

        geo = float(((iati.crs_donor_name == d) & (iati.n_locations.fillna(0) > 0)).sum())
        rows.append({"donor": d, "sdg": share("sdg_goal"), "marker": share("marker"),
                     "document": share("doc_cat"), "geocoded": geo / n if n else 0.0})
    return pd.DataFrame(rows)


def doc_category_mix(iati: pd.DataFrame, enrich: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """Activity counts per (donor, document category label). Limited to the
    `top` most common categories overall."""
    don = _ids_by_donor(iati)
    e = enrich[enrich.kind == "doc_cat"].merge(don, on="iati_identifier", how="inner").copy()
    e["label"] = e.code.map(DOC_CAT_LABELS).fillna(e.code)
    keep = e.label.value_counts().head(top).index
    e = e[e.label.isin(keep)]
    g = (e.groupby(["crs_donor_name", "label"]).iati_identifier.nunique()
         .rename("activities").reset_index())
    return g


def marker_coverage(iati: pd.DataFrame, enrich: pd.DataFrame) -> pd.DataFrame:
    """Per donor: share of activities tagging each policy marker (any significance).
    Returns a donor-indexed frame with one column per marker label."""
    don = _ids_by_donor(iati)
    e = enrich[enrich.kind == "marker"].merge(don, on="iati_identifier", how="inner").copy()
    e["label"] = e.code.map(MARKER_LABELS)
    e = e.dropna(subset=["label"])
    out = {}
    for d in FOCUS_DONORS:
        n = int((iati.crs_donor_name == d).sum())
        sub = e[e.crs_donor_name == d]
        counts = sub.groupby("label").iati_identifier.nunique()
        out[d] = {lab: (counts.get(lab, 0) / n if n else 0.0) for lab in MARKER_LABELS.values()}
    return pd.DataFrame(out).T   # rows=donors, cols=markers
