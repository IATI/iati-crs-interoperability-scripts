"""CRS ↔ IATI agency-name reconciliation (handshake support).

Layered, auditable matching of CRS agencies to IATI reporting organisations,
per reporter (country). This module *reuses* the curated normalisation and the
hand-built alias dictionary in :mod:`src.agency_match_v2` and adds:

* word-order-invariant scoring (so "State Department" == "Department of State");
* a tidy per-country reconciliation that buckets every agency into
  ``matched`` / ``crs_only`` / ``iati_only`` (plus a ``review`` band for
  borderline pairs that a human should confirm), recording the layer that
  produced each match and an explicit confidence.

Match layers, in priority order:

* **code**  — IATI activity already carries a resolved CRS agency code.
* **alias** — IATI reporting-org name resolves through the curated dictionary.
* **fuzzy** — normalised, word-order-invariant token-set similarity ≥ threshold.

Output schema (one row per agency or pair)::

    country, crs_agency, crs_code, crs_projects,
    iati_org, iati_ref, iati_activities,
    layer, score, confidence, decision
"""
from __future__ import annotations

import pandas as pd

from src.agency_match_v2 import (
    AGENCY_ALIASES,
    lookup_alias,
    normalise as _normalise,
    tokens as _tokens,
)

try:  # rapidfuzz gives a proper token-set ratio; fall back to stdlib if absent.
    from rapidfuzz import fuzz

    def _token_set_ratio(a: str, b: str) -> float:
        return float(fuzz.token_set_ratio(a, b))
except Exception:  # pragma: no cover - exercised only without rapidfuzz
    from difflib import SequenceMatcher

    def _token_set_ratio(a: str, b: str) -> float:
        return 100.0 * SequenceMatcher(None, a, b).ratio()


# Confidence thresholds for the fuzzy layer. A minimum number of *shared
# significant tokens* is required before a fuzzy match is even considered, so
# that pairs sharing only generic words ("international", "development",
# "foundation") are not matched — a common false-positive among NGOs.
FUZZY_ACCEPT = 92.0      # >= this is accepted as a match
FUZZY_HIGH = 97.0        # >= this is "high" confidence
REVIEW_FLOOR = 88.0      # [REVIEW_FLOOR, FUZZY_ACCEPT) is surfaced for manual review
MIN_SHARED_TOKENS = 2    # a fuzzy candidate must share at least this many tokens


# --- normalisation primitives ---------------------------------------------

def normalize_name(name: str | None) -> str:
    """Canonical lowercase ASCII form (reuses :func:`agency_match_v2.normalise`)."""
    return _normalise(name)


def token_sort_key(name: str | None) -> str:
    """Significant tokens, sorted — invariant to word order and stopwords."""
    return " ".join(sorted(_tokens(name, drop_geo=False)))


def acronym(name: str | None) -> str:
    """Initials of the significant tokens, e.g. 'FMECD' for the German BMZ name."""
    return "".join(t[0].upper() for t in _tokens(name, drop_geo=False))


def score_pair(a: str | None, b: str | None) -> float:
    """Word-order-invariant similarity in [0, 100]."""
    return _token_set_ratio(token_sort_key(a), token_sort_key(b))


# --- alias resolution -------------------------------------------------------

# Global resolver: every alias key and every canonical value maps to the
# normalised canonical form, so aliases and the canonical name itself agree.
_GLOBAL_RESOLVE: dict[str, str] = {}
for _country, _d in AGENCY_ALIASES.items():
    for _k, _v in _d.items():
        _nv = _normalise(_v)
        _GLOBAL_RESOLVE.setdefault(_normalise(_k), _nv)
        _GLOBAL_RESOLVE.setdefault(_nv, _nv)


def resolve_alias(name: str | None, country: str | None = None) -> str:
    """Resolve ``name`` to a canonical normalised form via the alias dictionary.

    Falls back to :func:`token_sort_key` when the name is unknown, so two
    word-order variants of an unlisted agency still compare equal.
    """
    key = _normalise(name)
    if country and country in AGENCY_ALIASES:
        d = AGENCY_ALIASES[country]
        if key in d:
            return _normalise(d[key])
        for v in d.values():
            if _normalise(v) == key:
                return key
    if key in _GLOBAL_RESOLVE:
        return _GLOBAL_RESOLVE[key]
    return token_sort_key(name)


# --- per-country reconciliation --------------------------------------------

def _row(country, decision, layer=None, score=None, confidence=None,
         crs=None, iati=None) -> dict:
    return {
        "country": country,
        "crs_agency": (crs.get("agency_name") if crs is not None else None),
        "crs_code": (crs.get("agency_code") if crs is not None else None),
        "crs_projects": (crs.get("crs_projects") if crs is not None else None),
        "iati_org": (iati.get("reporting_org_name") if iati is not None else None),
        "iati_ref": (iati.get("reporting_org_ref") if iati is not None else None),
        "iati_activities": (iati.get("iati_activities") if iati is not None else None),
        "layer": layer,
        "score": (round(float(score), 1) if score is not None else None),
        "confidence": confidence,
        "decision": decision,
    }


def reconcile_country(crs_df: pd.DataFrame, iati_df: pd.DataFrame, country: str,
                      *, fuzzy_threshold: float = FUZZY_ACCEPT) -> pd.DataFrame:
    """Reconcile one reporter's CRS agencies against its IATI reporting orgs.

    ``crs_df`` needs ``agency_code`` and ``agency_name`` (``crs_projects``
    optional); ``iati_df`` needs ``reporting_org_ref`` and ``reporting_org_name``
    (``iati_activities`` and ``crs_agency_code`` optional). Returns one row per
    matched pair and per unmatched agency/org.
    """
    crs = crs_df.reset_index(drop=True).copy()
    iati = iati_df.reset_index(drop=True).copy()
    crs["_n"] = crs["agency_name"].map(_normalise)

    rows: list[dict] = []
    used_iati: set[int] = set()
    used_crs: set[int] = set()

    def crs_index_by_name(target_norm: str):
        hits = crs.index[crs["_n"] == target_norm].tolist()
        return hits[0] if hits else None

    # Layer 1 — DAC agency code carried on the IATI activity (real data only).
    code_col = next((c for c in ("crs_agency_code", "agency_code") if c in iati.columns), None)
    if code_col is not None and "agency_code" in crs.columns:
        crs_by_code = {c: i for i, c in crs["agency_code"].items()}
        for j, code in iati[code_col].items():
            if pd.notna(code) and code in crs_by_code:
                ci = crs_by_code[code]
                rows.append(_row(country, "matched", "code", 100.0, "high",
                                 crs.loc[ci], iati.loc[j]))
                used_iati.add(j); used_crs.add(ci)

    # Layer 2 — curated alias dictionary.
    for j in iati.index:
        if j in used_iati:
            continue
        target = lookup_alias(iati.at[j, "reporting_org_name"], country)
        if target:
            ci = crs_index_by_name(_normalise(target))
            if ci is not None:
                rows.append(_row(country, "matched", "alias", 100.0, "high",
                                 crs.loc[ci], iati.loc[j]))
                used_iati.add(j); used_crs.add(ci)

    # Layer 3 — word-order-invariant fuzzy similarity (best CRS per IATI org).
    # Only candidates sharing >= MIN_SHARED_TOKENS significant tokens are
    # considered; a token-subset relationship, or a similarity >= FUZZY_ACCEPT,
    # is accepted; the narrow band below is surfaced for manual review.
    for j in iati.index:
        if j in used_iati:
            continue
        name = iati.at[j, "reporting_org_name"]
        itoks = set(_tokens(name, drop_geo=False))
        best_ci, best, best_subset = None, 0.0, False
        for ci in crs.index:
            ctoks = set(_tokens(crs.at[ci, "agency_name"], drop_geo=False))
            if len(itoks & ctoks) < MIN_SHARED_TOKENS:
                continue
            s = score_pair(crs.at[ci, "agency_name"], name)
            if s > best:
                best_ci, best = ci, s
                best_subset = bool(itoks and ctoks and (itoks <= ctoks or ctoks <= itoks))
        if best_ci is None:
            continue  # no eligible candidate → falls through to iati_only
        if best_subset or best >= fuzzy_threshold:
            conf = "high" if best >= FUZZY_HIGH else "medium"
            rows.append(_row(country, "matched", "fuzzy", best, conf,
                             crs.loc[best_ci], iati.loc[j]))
            used_iati.add(j); used_crs.add(best_ci)
        elif best >= REVIEW_FLOOR:
            # Borderline — surface for manual confirmation, do not count as matched.
            rows.append(_row(country, "review", "fuzzy", best, "review",
                             crs.loc[best_ci], iati.loc[j]))
            used_iati.add(j)

    # Residuals.
    for ci in crs.index:
        if ci not in used_crs:
            rows.append(_row(country, "crs_only", crs=crs.loc[ci]))
    for j in iati.index:
        if j not in used_iati:
            rows.append(_row(country, "iati_only", iati=iati.loc[j]))

    return pd.DataFrame(rows)


def reconcile_all(crs_universe: pd.DataFrame, iati_universe: pd.DataFrame, *,
                  crs_country_col: str = "donor_name",
                  iati_country_col: str = "crs_donor_name") -> pd.DataFrame:
    """Reconcile every reporter present in both universes; concatenate results."""
    countries = sorted(
        set(crs_universe[crs_country_col].dropna())
        & set(iati_universe[iati_country_col].dropna())
    )
    parts = [
        reconcile_country(
            crs_universe[crs_universe[crs_country_col] == c],
            iati_universe[iati_universe[iati_country_col] == c],
            c,
        )
        for c in countries
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
