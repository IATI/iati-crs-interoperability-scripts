"""Improved agency-matching for the second-pass EDA (`notebooks_2/`).

The existing matcher in :mod:`src.analysis_agency_match` checks XM-DAC codes
first, then falls back to a strict Jaccard token-overlap. That leaves three
classes of obvious match on the floor:

1. Publishers whose IATI activity rows already carry a populated
   ``crs_agency_name`` (because :func:`src.crosswalk.add_crs_mapping` resolved
   the agency upstream) but whose code can't be looked up in the agency table.
2. Well-known acronyms that token-overlap cannot bridge — FCDO ↔ "Foreign,
   Commonwealth and Development Office", DFID ↔ same, BMZ ↔ German full name,
   Danida ↔ "Ministry of Foreign Affairs", KfW ↔ "KfW Bankengruppe", …
3. Pairs where one side's name is a strict subset of the other — e.g.
   "Ministry of Foreign Affairs" ⊆ "Ministry of Foreign Affairs, Danida".

The v2 matcher walks four layers in priority order:

* **L1 — XM-DAC code** (same as v1; preserved for back-compatibility).
* **L2 — parquet ``crs_agency_name``** (per-publisher mode of the column the
  upstream crosswalk already populated).
* **L3 — per-country alias dictionary** (small, hand-curated, transparent).
* **L4 — token-subset / strong fuzzy match** (token-normalised; either side's
  significant-token set must be a subset of the other, or string-similarity
  ≥ 0.90).

After the four layers, every unmatched IATI publisher is labelled by
:func:`classify_publisher` with a coarse organisation type so downstream
notebooks can split the "IATI-only" pile into informative buckets instead of
a single opaque count.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Name normalisation
# ---------------------------------------------------------------------------

# Words to drop before comparing two names. Includes English + the most common
# function words in German / Dutch / Danish since those appear in agency names.
_STOPWORDS: set[str] = {
    "the", "of", "for", "and", "to", "a", "an", "in",
    "de", "der", "die", "das", "und", "fur", "fuer", "im", "am",
    "den", "het", "van", "voor", "en", "een",
    "og", "af", "i",
}

# Geographic adjectives we shouldn't lean on for similarity (they describe the
# country, not the agency).
_GEO_TOKENS: set[str] = {
    "germany", "german", "deutschland",
    "denmark", "danish", "danmark",
    "netherlands", "dutch", "holland", "nederland",
    "uk", "united", "kingdom", "british", "britain",
}


def normalise(name: str | None) -> str:
    """Return the canonical lowercase ASCII form of ``name`` (no punctuation)."""

    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.lower()
    s = re.sub(r"\(.*?\)", " ", s)              # drop parenthetical translations
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokens(name: str | None, *, drop_geo: bool = True) -> list[str]:
    """Tokenise ``name`` after stopword and (optionally) geo-token removal."""

    out: list[str] = []
    for w in normalise(name).split():
        if len(w) <= 1:
            continue
        if w in _STOPWORDS:
            continue
        if drop_geo and w in _GEO_TOKENS:
            continue
        out.append(w)
    return out


def fuzzy_match(a: str | None, b: str | None) -> tuple[bool, float]:
    """Token-subset + string-similarity test. Returns (ok, score) in [0, 1]."""

    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return False, 0.0
    sa, sb = set(ta), set(tb)
    inter = sa & sb
    union = sa | sb
    jac = len(inter) / len(union)
    ratio = difflib.SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio()
    subset = sa <= sb or sb <= sa
    # Accept if: one side's tokens are a subset of the other (and at least one
    # token in common), OR Jaccard ≥ 0.6 with ≥ 2 shared tokens, OR very strong
    # string similarity.
    ok = (subset and len(inter) >= 1) or (jac >= 0.6 and len(inter) >= 2) or ratio >= 0.90
    return ok, round(max(jac, ratio), 3)


# ---------------------------------------------------------------------------
# Per-country alias dictionary (L3)
# ---------------------------------------------------------------------------

# Each entry maps an acronym, short form, or legacy name to the canonical CRS
# agency name for that country. The values must match the CRS ``agency_name``
# field exactly (case-insensitive); the keys are normalised at lookup time.
AGENCY_ALIASES: dict[str, dict[str, str]] = {
    "Germany": {
        "bmz": "Federal Ministry for Economic Cooperation and Development",
        "federal ministry for economic cooperation and development bmz":
            "Federal Ministry for Economic Cooperation and Development",
        "giz": "Deutsche Gesellschaft für Internationale Zusammenarbeit (GIZ) GmbH",
        "deutsche gesellschaft fur internationale zusammenarbeit giz gmbh":
            "Deutsche Gesellschaft für Internationale Zusammenarbeit (GIZ) GmbH",
        "kfw": "Kreditanstalt für Wiederaufbau",
        "kfw bankengruppe": "Kreditanstalt für Wiederaufbau",
        "kreditanstalt fur wiederaufbau": "Kreditanstalt für Wiederaufbau",
        "auswaertiges amt": "Federal Foreign Office",
        "auswartiges amt": "Federal Foreign Office",
        "fo germany": "Federal Foreign Office",
        "federal foreign office": "Federal Foreign Office",
        "iki secretariat":
            "Federal Ministry for Economic Affairs and Climate Action",
        "bmu iki":
            "Federal Ministry for Economic Affairs and Climate Action",
    },
    "Denmark": {
        "danida": "Ministry of Foreign Affairs",
        "ministry of foreign affairs danida": "Ministry of Foreign Affairs",
        "danish international development agency danida":
            "Danish International Development Agency",
        "ifu": "Investment Fund For Developing Countries",
        "investment fund for developing countries":
            "Investment Fund For Developing Countries",
    },
    "Netherlands": {
        # CRS labels the Dutch MFA "Ministry of Foreign Affairs of the Netherlands"
        # (not the bare "Ministry of Foreign Affairs"); target the exact CRS string so
        # the publisher 'minbuza_nl' matches at L3 rather than weak L4 fuzzy.
        "minbuza nl": "Ministry of Foreign Affairs of the Netherlands",
        "minbuza": "Ministry of Foreign Affairs of the Netherlands",
        "ministry of foreign affairs of the netherlands":
            "Ministry of Foreign Affairs of the Netherlands",
        # DGGF (Dutch Good Growth Fund) — IATI publisher 'dggf_financing_local_smes'
        # surfaces under the legal-entity name in the activity narrative.
        "dggf financing local smes":
            "Dutch Good Growth Fund – Financing Local SMEs",
        "stichting fondsbeheer dggf lokaal mkb":
            "Dutch Good Growth Fund – Financing Local SMEs",
        # FMO — the Dutch development finance company is recorded in CRS under a
        # description rather than its short name. Mapping both.
        "fmo": "NLD Gov. through NLD Inv Bank for Developing Countries",
        "nederlandse financierings maatschappij voor ontwikkelingslanden nv":
            "NLD Gov. through NLD Inv Bank for Developing Countries",
        # Atradius DSB — the Dutch state export-credit insurer that succeeded
        # NCM (Nederlandsche Credietverzekering Maatschappij), which is how
        # CRS still labels the agency.
        "adsb": "NCM Credit Management Worldwide",
        "atradius dutch state business": "NCM Credit Management Worldwide",
    },
    "United Kingdom": {
        "fcdo": "Foreign, Commonwealth and Development Office",
        "foreign commonwealth development office":
            "Foreign, Commonwealth and Development Office",
        "uk foreign commonwealth development office":
            "Foreign, Commonwealth and Development Office",
        "uk foreign commonwealth development office fcdo":
            "Foreign, Commonwealth and Development Office",
        "dfid": "Foreign, Commonwealth and Development Office",
        "department for international development":
            "Foreign, Commonwealth and Development Office",
        "fco": "Foreign, Commonwealth and Development Office",
        "foreign and commonwealth office":
            "Foreign, Commonwealth and Development Office",
        "beis": "Department for Business, Energy and Industrial Strategy",
        "department for business energy industrial strategy":
            "Department for Business, Energy and Industrial Strategy",
        "dsit": "Department for Science, Innovation and Technology",
        "department for science innovation and technology":
            "Department for Science, Innovation and Technology",
        "dhsc": "Department of Health and Social Care",
        "uk department of health and social care dhsc":
            "Department of Health and Social Care",
        "defra": "Department for Environment, Food and Rural Affairs",
        "department for environment food and rural affairs":
            "Department for Environment, Food and Rural Affairs",
        "defra transparency": "Department for Environment, Food and Rural Affairs",
        "bii": "British International Investment",
        "british international investment plc": "British International Investment",
    },
    # United States — added for the new report (DK/DE/NL/US deep dive). Targets are
    # the exact CRS `agency_name` strings for the US donor; keys are normalised
    # publisher slugs and reporting-org names. One justification per non-obvious pair.
    "United States": {
        # USAID publishes as "U.S. Agency for International Development"; CRS drops "U.S.".
        "usaid": "Agency for International Development",
        "u s agency for international development": "Agency for International Development",
        "us agency for international development": "Agency for International Development",
        "agency for international development": "Agency for International Development",
        # State Dept: IATI "Department of State" vs CRS "State Department" (word order).
        "state": "State Department",
        "department of state": "State Department",
        "state department": "State Department",
        "dod": "Department of Defense",
        "department of defense": "Department of Defense",
        "doi": "Department of the Interior",
        "department of the interior": "Department of the Interior",
        # IATI "Inter-American Foundation" vs CRS "Inter-American Development Foundation".
        "iaf": "Inter-American Development Foundation",
        "inter american foundation": "Inter-American Development Foundation",
        "inter american development foundation": "Inter-American Development Foundation",
        "millenniumchallenge": "Millennium Challenge Corporation",
        "mcc": "Millennium Challenge Corporation",
        "millennium challenge corporation": "Millennium Challenge Corporation",
        # USADF publishes as "African Development Foundation" (CRS agency 13).
        "usadf": "African Development Foundation",
        "african development foundation": "African Development Foundation",
        "treasury": "Department of the Treasury",
        "department of the treasury": "Department of the Treasury",
        "ustda": "Trade and Development Agency",
        "trade and development agency": "Trade and Development Agency",
        "hhs": "Department of Health and Human Services",
        "department of health and human services": "Department of Health and Human Services",
        "usda": "Department of Agriculture",
        "department of agriculture": "Department of Agriculture",
        "peace": "Peace Corps",
        "peace corps": "Peace Corps",
        "doe": "Department of Energy",
        "department of energy": "Department of Energy",
        "doj": "Department of Justice",
        "department of justice": "Department of Justice",
        "department of labor": "Department of Labor",
        "department of commerce": "Department of Commerce",
        "department of transportation": "Department of Transportation",
        "department of homeland security": "Department of Homeland Security",
        "epa": "Environmental Protection Agency",
        "environmental protection agency": "Environmental Protection Agency",
        # OPIC merged into DFC (2019); CRS still lists both. Map each to its own code.
        "opic": "Overseas Private Investment Corporation",
        "overseas private investment corporation": "Overseas Private Investment Corporation",
        "dfc": "International Development Finance Corporation",
        "us international development finance corporation":
            "International Development Finance Corporation",
        "u s international development finance corporation":
            "International Development Finance Corporation",
    },
    # France — AFD publishes under its acronym; the MFA under MEAE/MAEDI.
    "France": {
        "afd": "French Development Agency",
        "agence francaise de developpement": "French Development Agency",
        "french development agency": "French Development Agency",
        "meae": "Ministry of Foreign Affairs",
        "maedi": "Ministry of Foreign Affairs",
        "mae": "Ministry of Foreign Affairs",
        "ministere de l europe et des affaires etrangeres": "Ministry of Foreign Affairs",
    },
    # Canada — GAC's IATI publisher kept the legacy DFATD/DFAIT name.
    "Canada": {
        "foreign affairs trade and development canada": "Global Affairs Canada",
        "dfatd": "Global Affairs Canada",
        "dfait": "Global Affairs Canada",
        "global affairs canada": "Global Affairs Canada",
        "cida": "Global Affairs Canada",
    },
    # Australia — DFAT publishes the aid programme as "Australian Aid".
    "Australia": {
        "australian aid": "Australian Government",
        "australia aid": "Australian Government",
        "dfat": "Australian Government",
        "department of foreign affairs and trade": "Australian Government",
    },
    # Sweden — Sida's IATI publisher is simply named "Sweden".
    "Sweden": {
        "sweden": "Swedish International Development Authority",
        "sida": "Swedish International Development Authority",
        "swedish international development cooperation agency":
            "Swedish International Development Authority",
    },
    # Norway — Norad and the MFA; Norad's full name varies on hyphenation.
    "Norway": {
        "norad": "Norwegian Agency for Development Co-operation",
        "norwegian agency for development cooperation":
            "Norwegian Agency for Development Co-operation",
    },
    # EU Institutions — the European Commission publishes to IATI through its Directorates-General
    # (INTPA, NEAR, FPI, ECHO), whose IATI names do not string-match the CRS agency "European
    # Commission". The XI-IATI-EC_* refs are also attributed to donor 918 / agency 1 upstream
    # (src.ec_attribution); this alias is the defensive name-level counterpart.
    "EU Institutions": {
        "european commission directorate general for international partnerships": "European Commission",
        "european commission directorate general for neighbourhood and enlargement negotiations": "European Commission",
        "european commission service for foreign policy instruments": "European Commission",
        "directorate general for european civil protection and humanitarian aid operations": "European Commission",
        "directorate general for european civil protection and humanitarian aid operations echo": "European Commission",
    },
}


def lookup_alias(name: str | None, country: str) -> str | None:
    """Look ``name`` up in :data:`AGENCY_ALIASES` for ``country``. Returns the
    canonical CRS agency name or ``None``."""

    if not name:
        return None
    key = normalise(name)
    if not key:
        return None
    return AGENCY_ALIASES.get(country, {}).get(key)


# ---------------------------------------------------------------------------
# Publisher-kind classifier
# ---------------------------------------------------------------------------

_MULTILATERAL = (
    "united nations", "unicef", "undp", "unfpa", "unhcr", "unesco", "unops",
    "un women", "world health organization", "world health organisation", "who ",
    " who", "world bank", "international monetary fund", "fao", "world food programme",
    "ifad", "oecd", "european union", "european commission", "european investment",
)
_GOVERNMENT = (
    "ministry", "ministerium", "department for", "department of", "federal ",
    "government", "national agency", "embassy", "consulate", "directorate",
    "office for", "office of", "agency for", "agence", "authority",
    "presidency", "kingdom of", "kommune", "kommunen",
)
_NGO = (
    "ngo", "society", "foundation", "trust ", "trust,", " trust",
    "charity", "aid", "relief", "rescue", "humanitarian",
    "refugee council", "refugee", "refugees",
    "diaconia", "diakonia", "caritas", "oxfam", "save the children", "red cross",
    "red crescent", "world vision", "actionaid", "action aid", "concern",
    "cordaid", "trocaire", "tdh", "war child", "plan international",
    "danchurch", "danish refugee", "danish red cross", "danish family planning",
    "msf", "doctors without borders", "medecins sans frontieres",
    "church", "kirken", "kirke",
    "fund for", "popular movement", "civil society", "novib", "novum",
    "voluntary service", "amnesty", "transparency international",
)
_IMPLEMENTING_PARTNER = (
    "consulting", "consultants", "implementation", "contracting", "advisors",
    "advisory", "partners llp", "partners ltd", "partners limited",
    "international development", "associates", "solutions", "global development",
)
_RESEARCH_ACADEMIC = (
    "university", "universitat", "universiteit", "institute", "institut",
    "academy", "research centre", "research center", "school of",
    "polytechnic", "college", "centre for", "center for",
)
_PRIVATE_SECTOR = (
    "gmbh", "ag ", " ag", "plc ", " plc", "ltd ", " ltd", "limited",
    "corporation", "company", " inc", "inc.", "llc", "lp ", " bv",
    "bank", "capital", "investments", "private equity", "venture",
)


def classify_publisher(
    reporting_org_name: str | None,
    reporting_org_type: str | None = None,
    crs_agency_code: float | int | None = None,
) -> str:
    """Return a coarse organisation type: ``government_agency`` / ``ngo_civil_society``
    / ``multilateral`` / ``implementing_partner`` / ``research_academic`` /
    ``private_sector`` / ``other``.

    A non-null ``crs_agency_code`` short-circuits the classification to
    ``government_agency`` because anything coded in the DAC agency table is by
    definition a reporting government entity.
    """

    if pd.notna(crs_agency_code) and crs_agency_code is not None:
        return "government_agency"

    # IATI organisation-type codes (https://iatistandard.org/en/iati-standard/203/codelists/organisationtype/)
    if pd.notna(reporting_org_type) and reporting_org_type is not None:
        t = str(reporting_org_type).strip()
        if t in {"10", "11"}:
            return "government_agency"
        if t == "15":
            return "implementing_partner"     # "Other Public Sector"
        if t in {"21", "22"}:
            return "ngo_civil_society"        # NGOs (intl / national)
        if t == "23":
            return "ngo_civil_society"        # regional NGO
        if t == "24":
            return "ngo_civil_society"        # partnership
        if t in {"30", "40"}:
            return "multilateral"
        if t == "60":
            return "ngo_civil_society"        # foundation
        if t == "70":
            return "private_sector"
        if t == "71":
            return "private_sector"
        if t == "80":
            return "research_academic"

    name = (reporting_org_name or "").lower()
    if not name:
        return "other"

    def _hit(needles: tuple[str, ...]) -> bool:
        return any(n in name for n in needles)

    if _hit(_MULTILATERAL):
        return "multilateral"
    if _hit(_GOVERNMENT):
        return "government_agency"
    if _hit(_NGO):
        return "ngo_civil_society"
    if _hit(_RESEARCH_ACADEMIC):
        return "research_academic"
    if _hit(_IMPLEMENTING_PARTNER):
        return "implementing_partner"
    if _hit(_PRIVATE_SECTOR):
        return "private_sector"
    return "other"


# ---------------------------------------------------------------------------
# Per-country matching driver
# ---------------------------------------------------------------------------


def _crs_agencies(crs: pd.DataFrame, country: str) -> pd.DataFrame:
    # Drop rows with no agency name: they cannot be matched and would otherwise
    # appear as a phantom "crs_only" group, breaking the agency-count arithmetic.
    sub = crs[(crs["donor_name"] == country) & (crs["agency_name"].notna())]
    return (sub.groupby(["agency_code", "agency_name"], dropna=False)
            .agg(crs_projects=("project_number", "count"),
                 crs_disb_musd=("usd_disbursement", "sum"))
            .reset_index())


def _iati_publishers(iati: pd.DataFrame, country: str, names: dict) -> pd.DataFrame:
    """One row per IATI publisher_folder for the country, with the columns the
    v2 matcher needs: code, the parquet's ``crs_agency_name``, the modal
    reporting-org name/type, totals, and the reporting-org ref."""

    def _mode_nonnull(s: pd.Series):
        s = s.dropna()
        if s.empty:
            return None
        m = s.mode()
        return m.iat[0] if not m.empty else s.iat[0]

    sub = iati[iati["crs_donor_name"] == country]
    g = (sub.groupby("publisher_folder")
         .agg(iati_activities=("iati_identifier", "count"),
              iati_disb_musd=("disbursement_usd", lambda x: x.sum() / 1e6),
              crs_agency_code=("crs_agency_code", _mode_nonnull),
              crs_agency_name=("crs_agency_name", _mode_nonnull),
              reporting_org_ref=("reporting_org_ref", _mode_nonnull),
              reporting_org_name=("reporting_org_name", _mode_nonnull),
              reporting_org_type=("reporting_org_type", _mode_nonnull))
         .reset_index())
    g["display_name"] = g["publisher_folder"].map(names).fillna(g["reporting_org_name"]).fillna(g["publisher_folder"])
    return g


def _safe_str(v) -> str | None:
    """Return ``v`` as a non-empty stripped str, or ``None`` for NaN/NA/empty."""

    if v is None:
        return None
    # pandas NA / numpy NaN safe check (works for both)
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass  # Non-scalar value — fall through
    s = str(v).strip()
    return s if s else None


def _match_one(rep: pd.Series, ca: pd.DataFrame, country: str) -> tuple[int | None, str, float]:
    """Return (matched_index_in_ca, layer, score) for one IATI publisher row.

    Layer one of "L1" / "L2" / "L3" / "L4" / "none".
    """

    # L1 — XM-DAC agency code, looked up in the country's CRS agency table.
    code = rep["crs_agency_code"]
    if pd.notna(code):
        hit = ca.index[ca["agency_code"] == code]
        if len(hit):
            return int(hit[0]), "L1", 1.0

    # L2 — the parquet's already-attached crs_agency_name (set by crosswalk).
    parquet_name = _safe_str(rep.get("crs_agency_name"))
    if parquet_name:
        key = normalise(parquet_name)
        if key:
            for j, ag in ca.iterrows():
                if normalise(ag["agency_name"]) == key:
                    return int(j), "L2", 1.0

    # L3 — per-country alias dictionary. Try both the display name and the
    # publisher slug, so e.g. "fcdo" / "FCDO" / "UK - Foreign, Commonwealth
    # Development Office (FCDO)" all hit.
    for raw in (rep.get("display_name"), rep.get("reporting_org_name"),
                rep.get("publisher_folder")):
        src_name = _safe_str(raw)
        if not src_name:
            continue
        target = lookup_alias(src_name, country)
        if target:
            t_key = normalise(target)
            for j, ag in ca.iterrows():
                if normalise(ag["agency_name"]) == t_key:
                    return int(j), "L3", 0.95

    # L4 — token-subset or strong fuzzy match.
    best_j, best_score = None, 0.0
    for raw in (rep.get("display_name"), rep.get("reporting_org_name")):
        src_name = _safe_str(raw)
        if not src_name:
            continue
        for j, ag in ca.iterrows():
            ok, score = fuzzy_match(src_name, ag["agency_name"])
            if ok and score > best_score:
                best_j, best_score = int(j), score
    if best_j is not None:
        return best_j, "L4", best_score

    return None, "none", 0.0


def agency_sets(crs: pd.DataFrame, iati: pd.DataFrame, country: str,
                names: dict) -> dict[str, pd.DataFrame]:
    """Return a dict with keys ``common``, ``crs_only``, ``iati_only`` and
    ``summary`` for a single country.

    ``common`` includes the layer (L1/L2/L3/L4) on which each pair was matched.
    ``iati_only`` is augmented with a ``publisher_kind`` column from
    :func:`classify_publisher`.
    """

    ca = _crs_agencies(crs, country)
    ir = _iati_publishers(iati, country, names)

    pairs: list[dict] = []
    matched_crs: set[int] = set()
    matched_iati: set[int] = set()

    # Many-to-one matching: each IATI publisher is matched independently to
    # its best CRS agency. Multiple IATI publishers may resolve to the same
    # CRS agency (e.g. several Danish or UK publishers all map to the
    # Ministry of Foreign Affairs / FCDO). The "common" table therefore
    # surfaces *every* successful mapping; "iati_only" is publishers with no
    # match at any layer; "crs_only" is CRS agencies that no IATI publisher
    # ever resolved to.
    order = ir.sort_values("iati_activities", ascending=False).index
    for i in order:
        rep = ir.loc[i]
        j, layer, score = _match_one(rep, ca, country)
        if j is None:
            continue
        pairs.append({
            "country": country,
            "crs_agency": ca.at[j, "agency_name"],
            "crs_agency_code": ca.at[j, "agency_code"],
            "crs_projects": int(ca.at[j, "crs_projects"]),
            "iati_publisher": rep["publisher_folder"],
            "iati_reporter_name": rep["display_name"],
            "iati_activities": int(rep["iati_activities"]),
            "matched_layer": layer,
            "match_score": score,
        })
        matched_crs.add(j)
        matched_iati.add(int(i))

    common = pd.DataFrame(pairs)
    if not common.empty:
        common = common.sort_values(["matched_layer", "iati_activities"],
                                    ascending=[True, False]).reset_index(drop=True)

    crs_only = (ca.loc[~ca.index.isin(matched_crs),
                       ["agency_name", "agency_code", "crs_projects", "crs_disb_musd"]]
                .assign(country=country)
                .sort_values("crs_projects", ascending=False)
                .reset_index(drop=True))

    iati_only = (ir.loc[~ir.index.isin(matched_iati),
                        ["publisher_folder", "display_name", "reporting_org_name",
                         "reporting_org_type", "reporting_org_ref",
                         "iati_activities", "iati_disb_musd", "crs_agency_code"]]
                 .assign(country=country)
                 .sort_values("iati_activities", ascending=False)
                 .reset_index(drop=True))
    # `apply(..., axis=1)` on an empty DataFrame returns a wide DataFrame and
    # pandas refuses to assign it to a single column. Guard explicitly.
    if iati_only.empty:
        iati_only["publisher_kind"] = pd.Series(dtype="object")
    else:
        iati_only["publisher_kind"] = iati_only.apply(
            lambda r: classify_publisher(r["reporting_org_name"],
                                         r.get("reporting_org_type"),
                                         r.get("crs_agency_code")),
            axis=1,
        )

    summary = pd.DataFrame([{
        "country": country,
        "crs_agencies_total": int(ca["agency_name"].nunique()),
        "iati_publishers_total": int(ir["publisher_folder"].nunique()),
        # All matched (IATI publisher → CRS agency) pairs, many-to-one allowed.
        "common_pairs": len(common),
        # Unique CRS agencies that at least one IATI publisher mapped to.
        "common_crs_agencies": int(common["crs_agency"].nunique()) if len(common) else 0,
        # Unique IATI publishers that were matched to any CRS agency.
        "common_iati_publishers": int(common["iati_publisher"].nunique()) if len(common) else 0,
        "common_L1": int((common["matched_layer"] == "L1").sum()) if len(common) else 0,
        "common_L2": int((common["matched_layer"] == "L2").sum()) if len(common) else 0,
        "common_L3": int((common["matched_layer"] == "L3").sum()) if len(common) else 0,
        "common_L4": int((common["matched_layer"] == "L4").sum()) if len(common) else 0,
        "crs_only": len(crs_only),
        "iati_only": len(iati_only),
    }])

    return {"common": common, "crs_only": crs_only, "iati_only": iati_only,
            "summary": summary}


def run_all(crs: pd.DataFrame, iati: pd.DataFrame, names: dict,
            countries: list[str], out_dir) -> pd.DataFrame:
    """Compute v2 sets for every country in ``countries``, save CSVs to
    ``out_dir`` (a path-like), return a single concatenated summary."""

    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[pd.DataFrame] = []
    kind_rows: list[dict] = []
    for c in countries:
        sets = agency_sets(crs, iati, c, names)
        safe = c.replace(" ", "_")
        sets["common"].to_csv(out_dir / f"agency_common_v2_{safe}.csv", index=False)
        sets["crs_only"].to_csv(out_dir / f"agency_crs_only_v2_{safe}.csv", index=False)
        sets["iati_only"].to_csv(out_dir / f"agency_iati_only_v2_{safe}.csv", index=False)
        summaries.append(sets["summary"])

        kind_counts = Counter(sets["iati_only"]["publisher_kind"])
        row = {"country": c, **{f"iati_only_{k}": int(v) for k, v in kind_counts.items()}}
        kind_rows.append(row)

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out_dir / "agency_set_summary_v2.csv", index=False)

    kinds = pd.DataFrame(kind_rows).fillna(0).astype({c: int for c in pd.DataFrame(kind_rows).columns if c != "country"}, errors="ignore")
    kinds.to_csv(out_dir / "iati_only_publisher_kinds_v2.csv", index=False)

    return summary
