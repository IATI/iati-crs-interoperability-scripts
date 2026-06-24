"""Description length & understandability metrics (dependency-light).

`textstat` is not installed, so readability is implemented here with a standard
Flesch reading-ease formula and a simple syllable heuristic — adequate for
*comparing* CRS vs IATI description quality (not for absolute grading).
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

_WORD = re.compile(r"[A-Za-z]+")
_SENT = re.compile(r"[.!?]+")
_VOWEL_GROUPS = re.compile(r"[aeiouy]+", re.I)


def _syllables(word: str) -> int:
    w = word.lower().rstrip("e")
    return max(1, len(_VOWEL_GROUPS.findall(w)))


def flesch_reading_ease(text: str | None) -> float:
    """Flesch reading ease (≈0–100, higher = easier). NaN for empty input."""
    if not text or not str(text).strip():
        return np.nan
    s = str(text)
    words = _WORD.findall(s)
    if not words:
        return np.nan
    sents = [x for x in _SENT.split(s) if x.strip()] or [s]
    W, S = len(words), max(1, len(sents))
    syl = sum(_syllables(w) for w in words)
    return 206.835 - 1.015 * (W / S) - 84.6 * (syl / W)


def type_token_ratio(text: str | None) -> float:
    """Lexical variety: unique words / total words. NaN for empty input."""
    if not text or not str(text).strip():
        return np.nan
    toks = [t.lower() for t in _WORD.findall(str(text))]
    return len(set(toks)) / len(toks) if toks else np.nan


def length_stats(series: pd.Series) -> dict:
    """Character-length summary for a text column (treats NA as empty)."""
    L = series.fillna("").astype(str).str.len()
    nonzero = L[L > 0]
    return {"n": int(len(series)), "pct_nonempty": float((L > 0).mean()),
            "median_len": float(nonzero.median()) if len(nonzero) else 0.0,
            "mean_len": float(nonzero.mean()) if len(nonzero) else 0.0}


def readability_sample(series: pd.Series, n: int = 4000, seed: int = 0) -> dict:
    """Median Flesch + median type-token ratio over a non-empty sample."""
    s = series.dropna().astype(str)
    s = s[s.str.len() > 0]
    if s.empty:
        return {"flesch_median": np.nan, "ttr_median": np.nan, "n": 0}
    if len(s) > n:
        s = s.sample(n, random_state=seed)
    fl = s.map(flesch_reading_ease)
    tt = s.map(type_token_ratio)
    return {"flesch_median": float(np.nanmedian(fl)),
            "ttr_median": float(np.nanmedian(tt)), "n": int(len(s))}
