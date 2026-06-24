"""Project-level CRS<->IATI matching engine (4-layer cascade).

All matcher functions are pure: they take pandas DataFrames with documented
column contracts and return a links DataFrame. I/O lives in src/build.py.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from . import config

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^a-z0-9\s]+")
_SEP = re.compile(r"[-_/.\s]+")
_DIGITS = re.compile(r"\d+")
_ALNUM = re.compile(r"[A-Za-z0-9]+")


def _isna(v) -> bool:
    # pd.isna handles None, float NaN, pd.NA and pd.NaT; guard against array-likes.
    try:
        return bool(pd.isna(v))
    except (ValueError, TypeError):
        return False


def clean_crs_id(v):
    """Cast to str, strip whitespace and a single trailing 'z'; None if missing."""
    if _isna(v):
        return None
    s = str(v).strip()
    if not s:
        return None
    return s[:-1] if s.endswith("z") else s


def norm_projnum(v) -> str:
    """Uppercase and remove separators, for substring containment tests."""
    if _isna(v):
        return ""
    return _SEP.sub("", str(v)).upper()


def clean_year(v):
    """Return an int year in [1990, 2027] else None (drops placeholders like 9999/1016)."""
    if _isna(v):
        return None
    try:
        y = int(float(v))
    except (TypeError, ValueError):
        return None
    return y if 1990 <= y <= 2027 else None


def text_blob(title, desc) -> str:
    """Lowercased, punctuation-stripped 'title description' for TF-IDF."""
    parts = [p for p in (title, desc) if not _isna(p)]
    s = " ".join(str(p) for p in parts).lower()
    s = _PUNCT.sub(" ", s)
    return _WS.sub(" ", s).strip()


def extract_projnum_tokens(identifier) -> list[str]:
    """Candidate project-number tokens from an IATI identifier string.

    Returns digit runs (>=3 chars) and alphanumeric tokens (>=4 chars),
    de-duplicated, longest first.
    """
    if _isna(identifier):
        return []
    s = str(identifier)
    toks = [t for t in _DIGITS.findall(s) if len(t) >= 3]
    toks += [t for t in _ALNUM.findall(s) if len(t) >= 4 and not t.isalpha()]
    seen, out = set(), []
    for t in sorted(toks, key=len, reverse=True):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


LINK_COLS = [
    "iati_identifier", "crs_donor_code", "matched_layer", "crs_id",
    "crs_project_number", "match_score", "confidence", "recipient_agree",
    "year_gap", "amount_ratio", "sim_score", "n_crs_rows",
]


def _accumulate(rep: dict, r) -> None:
    """Fold one CRS row into a project representative (sets of recipients/years)."""
    if not _isna(r.recipient_iso2):
        rep["recipients"].add(r.recipient_iso2)
    if r.yr_clean is not None:
        rep["years"].add(r.yr_clean)
    if not _isna(r.dac_group):
        rep["dac_groups"].add(r.dac_group)
    if not _isna(r.usd_commitment):
        rep["usd_commitment"] += float(r.usd_commitment)
    rep["n_crs_rows"] += 1


def build_crs_index(crs: pd.DataFrame) -> dict:
    """Precompute lookup structures used by the matchers.

    One CRS project (a crs_id, or a donor+project_number) spans many rows with
    *different* recipients and years. Representatives therefore store the SET of
    recipient ISO2s and the SET of years, so confirmation and the validation audit
    test membership across the whole project rather than an arbitrary single row.
    """
    c = crs.copy()
    c["crs_id_clean"] = c["crs_id"].map(clean_crs_id)
    c["projnum_norm"] = c["project_number"].map(norm_projnum)
    c["yr_clean"] = c["year"].map(clean_year)

    crsid_to_rep: dict = {}
    for r in c.dropna(subset=["crs_id_clean"]).itertuples(index=False):
        rep = crsid_to_rep.get(r.crs_id_clean)
        if rep is None:
            rep = {"donor_code": r.donor_code, "recipients": set(), "years": set(),
                   "dac_groups": set(), "usd_commitment": 0.0, "n_crs_rows": 0}
            crsid_to_rep[r.crs_id_clean] = rep
        _accumulate(rep, r)

    # donor -> {projnum_norm: rep dict (with a representative crs_id/project_number)}
    donor_proj: dict = {}
    cc = c.dropna(subset=["projnum_norm"])
    cc = cc[cc["projnum_norm"] != ""]
    for r in cc.itertuples(index=False):
        table = donor_proj.setdefault(r.donor_code, {})
        rep = table.get(r.projnum_norm)
        if rep is None:
            rep = {"crs_id": clean_crs_id(r.crs_id), "project_number": r.project_number,
                   "recipients": set(), "years": set(), "dac_groups": set(),
                   "usd_commitment": 0.0, "n_crs_rows": 0}
            table[r.projnum_norm] = rep
        _accumulate(rep, r)
    return {"crsid_to_rep": crsid_to_rep, "donor_proj": donor_proj, "crs": c}


def _confirm(row, iy, recipients: set, years: set):
    """Confirmation signals against a project's recipient/year sets -> (recip, year) in {0,1}."""
    recip = row.get("primary_recipient_country")
    rc = 1 if (not _isna(recip) and recip in recipients) else 0
    yc = 1 if (iy is not None and any(abs(iy - y) <= 1 for y in years)) else 0
    return rc, yc


def _audit(iati_row, recipients: set, years: set, iati_commit, rep_commit):
    """Validation audit against the matched project's recipient/year SETS."""
    recip = iati_row.get("primary_recipient_country")
    recipient_agree = bool(not _isna(recip) and recip in recipients)
    iy = clean_year(iati_row.get("start_year"))
    year_gap = min((abs(iy - y) for y in years), default=np.nan) if iy is not None else np.nan
    # Guard zero/missing denominator; allow a legitimate 0.0 numerator.
    amount_ratio = (iati_commit / rep_commit) if (
        rep_commit and not _isna(rep_commit)
        and iati_commit is not None and not _isna(iati_commit)) else np.nan
    return recipient_agree, year_gap, amount_ratio


def layer1_crsid(iati: pd.DataFrame, idx: dict) -> pd.DataFrame:
    rep_map = idx["crsid_to_rep"]
    out = []
    for row in iati.to_dict("records"):
        for cand in (row.get("crsid_candidates") or []) + (row.get("donorref_candidates") or []):
            key = clean_crs_id(cand)
            if key and key in rep_map:
                r = rep_map[key]
                ra, yg, ar = _audit(row, r["recipients"], r["years"],
                                    row.get("commitment_usd"), r["usd_commitment"])
                out.append({
                    "iati_identifier": row["iati_identifier"],
                    "crs_donor_code": row.get("crs_donor_code"),
                    "matched_layer": "L1", "crs_id": key, "crs_project_number": None,
                    "match_score": 1.0, "confidence": "high",
                    "recipient_agree": ra, "year_gap": yg, "amount_ratio": ar,
                    "sim_score": np.nan, "n_crs_rows": r["n_crs_rows"],
                })
                break
    return pd.DataFrame(out, columns=LINK_COLS)


def layer2_projectnum(iati: pd.DataFrame, idx: dict) -> pd.DataFrame:
    donor_proj = idx["donor_proj"]
    out = []
    for row in iati.to_dict("records"):
        donor = row.get("crs_donor_code")
        table = donor_proj.get(donor)
        if not table:
            continue
        iy = clean_year(row.get("start_year"))
        best = None  # (conf, rep)
        for ref in (row.get("projref_candidates") or []):
            for tok in extract_projnum_tokens(ref) or [norm_projnum(ref)]:
                ntok = norm_projnum(tok)
                if len(ntok) < 4:  # short tokens collide; fuzzy matching is L3's job
                    continue
                rep = table.get(ntok)  # EXACT normalized project number only
                if not rep:
                    continue
                rc, yc = _confirm(row, iy, rep["recipients"], rep["years"])
                conf = rc + yc
                if best is None or conf > best[0]:
                    best = (conf, rep)
        # An exact A9 token can coincidentally equal an unrelated CRS project number
        # (observed ~0% year agreement), so require recipient/year confirmation.
        if best and best[0] >= 1:
            conf, rep = best
            ra, yg, ar = _audit(row, rep["recipients"], rep["years"],
                                row.get("commitment_usd"), rep["usd_commitment"])
            out.append({
                "iati_identifier": row["iati_identifier"],
                "crs_donor_code": donor, "matched_layer": "L2", "crs_id": rep["crs_id"],
                "crs_project_number": rep["project_number"], "match_score": 1.0, "confidence": "high",
                "recipient_agree": ra, "year_gap": yg, "amount_ratio": ar,
                "sim_score": np.nan, "n_crs_rows": rep["n_crs_rows"],
            })
    return pd.DataFrame(out, columns=LINK_COLS)


def _l3_scan(ntok: str, table: dict) -> list:
    """Full both-direction scan: exact (>=4) or substring containment either way
    (both >=5). Used for donors with small project tables where the linear scan is
    cheap and recall benefits from the token-inside-project-number direction."""
    out = []
    for pn, rep in table.items():
        if ntok == pn:
            out.append(rep)
        elif len(ntok) >= 5 and len(pn) >= 5 and (ntok in pn or pn in ntok):
            out.append(rep)
    return out


def _l3_candidates(ntok: str, table: dict) -> list:
    """CRS project reps matching an IATI token via O(1) dict lookups: an exact
    match (token len >=4) or a CRS project number that is a >=5-char substring of
    the token (donors embed the project number inside the IATI identifier). Avoids
    scanning the donor's whole project table — essential at all-donor scale where a
    single donor has >300k project numbers."""
    cands, seen = [], set()
    rep = table.get(ntok)
    if rep is not None:
        cands.append(rep)
        seen.add(ntok)
    L = len(ntok)
    if L >= 5:
        for size in range(L, 4, -1):                 # longest substrings first, down to 5
            for start in range(0, L - size + 1):
                sub = ntok[start:start + size]
                if sub in seen:
                    continue
                seen.add(sub)
                r = table.get(sub)
                if r is not None:
                    cands.append(r)
    return cands


def layer3_identifier_parse(iati: pd.DataFrame, idx: dict) -> pd.DataFrame:
    """Parse the IATI identifier for embedded project numbers; confirm with
    recipient and/or year. Score: +2 substring containment, +1 recipient,
    +1 year(±1), +1 sector(dac_group bonus). A match is accepted only when at
    least one of {recipient, year} confirms (so substring + sector alone is
    rejected), and total score >= L3_SCORE_ACCEPT."""
    donor_proj = idx["donor_proj"]
    out = []
    for row in iati.to_dict("records"):
        donor = row.get("crs_donor_code")
        table = donor_proj.get(donor)
        if not table:
            continue
        best = None  # (conf, score, rep)
        tokens = extract_projnum_tokens(row.get("iati_identifier"))
        iy = clean_year(row.get("start_year"))
        rdac = row.get("dac_group")
        full_scan = len(table) <= config.L3_FULL_SCAN_MAX
        for tok in tokens:
            ntok = norm_projnum(tok)
            if len(ntok) < 4:  # >=4 chars: short numeric tokens substring-match noise
                continue
            candidates = (_l3_scan(ntok, table) if full_scan else _l3_candidates(ntok, table))
            for rep in candidates:
                rc, yc = _confirm(row, iy, rep["recipients"], rep["years"])
                conf = rc + yc
                bonus = 1 if (not _isna(rdac) and rdac in rep["dac_groups"]) else 0
                score = 2 + conf + bonus
                if best is None or (conf, score) > (best[0], best[1]):
                    best = (conf, score, rep)
            if best and best[0] >= 1 and best[1] >= config.L3_SCORE_HIGH:
                break
        # require at least one confirmation signal AND the score threshold
        if best and best[0] >= 1 and best[1] >= config.L3_SCORE_ACCEPT:
            conf, score, rep = best
            ra, yg, ar = _audit(row, rep["recipients"], rep["years"],
                                row.get("commitment_usd"), rep["usd_commitment"])
            out.append({
                "iati_identifier": row["iati_identifier"],
                "crs_donor_code": donor, "matched_layer": "L3", "crs_id": rep["crs_id"],
                "crs_project_number": rep["project_number"], "match_score": float(score),
                "confidence": "high" if score >= config.L3_SCORE_HIGH else "medium",
                "recipient_agree": ra, "year_gap": yg, "amount_ratio": ar,
                "sim_score": np.nan, "n_crs_rows": rep["n_crs_rows"],
            })
    return pd.DataFrame(out, columns=LINK_COLS)


def _crs_text(c: pd.DataFrame) -> pd.Series:
    title = c.get("project_title")
    short = c.get("short_description")
    long = c.get("long_description")
    return [text_blob(t, " ".join(str(x) for x in (s, l) if not _isna(x)))
            for t, s, l in zip(
                title if title is not None else [None] * len(c),
                short if short is not None else [None] * len(c),
                long if long is not None else [None] * len(c))]


def layer4_semantic(iati: pd.DataFrame, idx: dict) -> pd.DataFrame:
    """TF-IDF cosine within (donor, recipient, year±1) blocks. Accept cosine >= L4_SIM_ACCEPT."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    crs = idx["crs"].copy()
    crs["crs_id_clean"] = crs["crs_id"].map(clean_crs_id)
    crs["_text"] = _crs_text(crs)
    crs["_y"] = crs["year"].map(clean_year)

    it = iati.copy()
    it["_text"] = [text_blob(t, d) for t, d in zip(it.get("title", [None] * len(it)),
                                                   it.get("description", [None] * len(it)))]
    it["_y"] = it["start_year"].map(clean_year)

    out = []
    for (donor, recip), ig in it.groupby(["crs_donor_code", "primary_recipient_country"], dropna=False):
        if all(len(t) < config.L4_MIN_TEXT_LEN for t in ig["_text"]):
            continue
        cg = crs[(crs["donor_code"] == donor) & (crs["recipient_iso2"] == recip)]
        if cg.empty:
            continue
        # Block-level year window: keep CRS rows within +-1 of any IATI year in the
        # block (a safe superset that never drops a per-row in-window candidate).
        iy_vals = [y for y in ig["_y"].tolist() if y is not None]
        if iy_vals:
            lo, hi = min(iy_vals) - 1, max(iy_vals) + 1
            cg = cg[cg["_y"].isna() | cg["_y"].between(lo, hi)]
        if cg.empty:
            continue
        # Cost guard: if still too many candidates, keep those closest in year to the
        # block's median IATI year (relevance-ranked, not arbitrary row order).
        if len(cg) > config.L4_MAX_CANDIDATES:
            if iy_vals:
                med = float(pd.Series(iy_vals).median())
                cg = (cg.assign(_d=(cg["_y"] - med).abs().fillna(1e9))
                        .sort_values("_d").head(config.L4_MAX_CANDIDATES).drop(columns="_d"))
            else:
                cg = cg.head(config.L4_MAX_CANDIDATES)
        corpus = list(cg["_text"]) + list(ig["_text"])
        try:
            vec = TfidfVectorizer(min_df=1, stop_words="english").fit(corpus)
        except ValueError:
            continue  # empty vocabulary
        cm = vec.transform(cg["_text"])
        im = vec.transform(ig["_text"])
        sims = cosine_similarity(im, cm)  # rows=iati, cols=crs
        cg_rec = cg.reset_index(drop=True)
        cg_years = list(cg_rec["_y"])
        for i, irow in enumerate(ig.to_dict("records")):
            row_sims = sims[i]
            iy = irow.get("_y")
            if iy is not None:
                # restrict to CRS rows within +-1 year (or unknown year) BEFORE argmax
                in_window = np.array([(cy is None) or (abs(iy - cy) <= 1) for cy in cg_years])
                if not in_window.any():
                    continue
                masked = np.where(in_window, row_sims, -1.0)
            else:
                masked = row_sims
            j = int(masked.argmax())
            if masked[j] < config.L4_SIM_ACCEPT:
                continue
            score = float(row_sims[j])
            crow = cg_rec.iloc[j]
            cy = crow["_y"]
            ra = bool(irow.get("primary_recipient_country") == crow["recipient_iso2"])
            yg = abs(iy - cy) if (iy is not None and cy is not None) else np.nan
            commit = crow.get("usd_commitment")
            icommit = irow.get("commitment_usd")
            ar = (icommit / commit) if (
                commit and not _isna(commit) and icommit is not None and not _isna(icommit)) else np.nan
            out.append({
                "iati_identifier": irow["iati_identifier"],
                "crs_donor_code": donor, "matched_layer": "L4",
                "crs_id": crow.get("crs_id_clean"), "crs_project_number": crow.get("project_number"),
                "match_score": score, "confidence": "high" if score >= config.L4_SIM_HIGH else "medium",
                "recipient_agree": ra, "year_gap": yg, "amount_ratio": ar,
                "sim_score": score, "n_crs_rows": np.nan,
            })
    return pd.DataFrame(out, columns=LINK_COLS)


def run_pipeline(iati: pd.DataFrame, crs: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Run L1>L2>L3>L4 cascade. Each IATI activity matched at most once (highest layer)."""
    idx = build_crs_index(crs)
    remaining = iati.copy()
    # Guard against duplicate IATI identifiers in published data: keep one row per
    # identifier so the cascade assigns each activity exactly once.
    if remaining["iati_identifier"].duplicated().any():
        remaining = remaining.drop_duplicates(subset="iati_identifier", keep="first")
    parts = []
    for name, fn in [("L1", layer1_crsid), ("L2", layer2_projectnum),
                     ("L3", layer3_identifier_parse), ("L4", layer4_semantic)]:
        if remaining.empty:
            break
        links = fn(remaining, idx)
        if verbose:
            print(f"{name}: {len(links)} matches (of {len(remaining)} remaining)")
        if not links.empty:
            parts.append(links)
            matched_ids = set(links["iati_identifier"])
            remaining = remaining[~remaining["iati_identifier"].isin(matched_ids)]
    if not parts:
        return pd.DataFrame(columns=LINK_COLS)
    return pd.concat(parts, ignore_index=True)[LINK_COLS]
