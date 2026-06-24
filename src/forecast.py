"""Next-year forecast for a short annual series: log-linear OLS trend + Monte-Carlo residual bands.

Designed for the 6-point (2019-2024) CRS gross-disbursement series of a country's linkable
agencies. Log-linear (fit ``log(value) ~ year``) captures multiplicative growth and guarantees a
positive forecast; ARIMA is deliberately avoided (far too few points). Series with fewer than four
positive years are carried forward at their last value and flagged, not trended.

The forecast is indicative trend-continuation: it does not model structural breaks (e.g. announced
2025 aid cuts). IATI 2025 forward budgets provide an independent, bottom-up cross-check.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MIN_POSITIVE_YEARS = 4


def _positive(years, values):
    ys, vs = np.asarray(years, float), np.asarray(values, float)
    m = vs > 0
    return ys[m], vs[m]


def loglinear_point(years, values, target_year) -> float:
    """Point forecast of ``target_year`` from a log-linear trend; last-value fallback if short."""
    ys, vs = _positive(years, values)
    if len(ys) < MIN_POSITIVE_YEARS:
        return float(np.asarray(values, float)[-1])
    b, a = np.polyfit(ys, np.log(vs), 1)                 # log(v) = a + b*year
    return float(np.exp(a + b * target_year))


def montecarlo_interval(years, values, target_year, n=4000, seed=0):
    """(median, 10th pct, 90th pct) for ``target_year`` via residual-resampled Monte-Carlo.

    Returns the carried-forward last value (no spread) for series shorter than
    ``MIN_POSITIVE_YEARS`` positive points.
    """
    ys, vs = _positive(years, values)
    if len(ys) < MIN_POSITIVE_YEARS:
        last = float(np.asarray(values, float)[-1])
        return last, last, last
    b, a = np.polyfit(ys, np.log(vs), 1)
    resid = np.log(vs) - (a + b * ys)
    sigma = resid.std(ddof=1) if len(resid) > 1 else 0.0
    rng = np.random.default_rng(seed)
    draws = np.exp(a + b * target_year
                   + rng.choice(resid, size=n, replace=True)      # bootstrap fit residuals
                   + rng.normal(0.0, sigma, size=n))              # + forecast noise
    return float(np.median(draws)), float(np.percentile(draws, 10)), float(np.percentile(draws, 90))


# --- IO wrappers ----------------------------------------------------------

def common_agency_series(proc, crosswalk_path, years=range(2019, 2025)) -> pd.DataFrame:
    """Per (country, year): CRS gross disbursement (USD) of the country's COMMON agencies."""
    xw = pd.read_csv(crosswalk_path)
    matched = xw[xw.decision == "matched"][["country", "crs_agency"]].dropna().drop_duplicates()
    crs = pd.read_parquet(Path(proc) / "CRS_enriched.parquet",
                          columns=["donor_name", "agency_name", "year", "usd_disbursement"])
    crs = crs[crs.year.isin(list(years))]
    key = matched.rename(columns={"country": "donor_name", "crs_agency": "agency_name"})
    com = crs.merge(key, on=["donor_name", "agency_name"])
    return (com.groupby(["donor_name", "year"]).usd_disbursement.sum().mul(1e6)
            .rename("crs_disb_usd").reset_index().rename(columns={"donor_name": "country"}))


def country_forecasts(proc, crosswalk_path, target_year=2025, n=4000, seed=0) -> pd.DataFrame:
    """Per country: 2025 common-agency CRS disbursement forecast (median + 80% interval)."""
    s = common_agency_series(proc, crosswalk_path)
    rows = []
    for country, g in s.sort_values("year").groupby("country"):
        ys, vs = g.year.tolist(), g.crs_disb_usd.tolist()
        med, lo, hi = montecarlo_interval(ys, vs, target_year, n=n, seed=seed)
        rows.append({"country": country, "last_year_disb_usd": float(vs[-1]),
                     "forecast_median_usd": med, "forecast_lo_usd": lo, "forecast_hi_usd": hi,
                     "n_pos_years": int((g.crs_disb_usd > 0).sum())})
    return pd.DataFrame(rows).sort_values("forecast_median_usd", ascending=False).reset_index(drop=True)


def iati_forward_budget(proc, crosswalk_path, year=2025) -> pd.DataFrame:
    """Per country: IATI forward budget (USD) on COMMON-agency activities dated ``year`` —
    an independent, bottom-up signal of planned spend to cross-check the statistical forecast."""
    xw = pd.read_csv(crosswalk_path)
    refs = xw[xw.decision == "matched"][["country", "iati_ref"]].dropna().drop_duplicates()
    ia = (pd.read_parquet(Path(proc) / "IATI_activities.parquet",
                          columns=["iati_identifier", "crs_donor_name", "reporting_org_ref",
                                   "budget_usd", "start_year"]).drop_duplicates("iati_identifier"))
    ia = ia[ia.start_year == year]
    ia = ia.merge(refs.rename(columns={"country": "crs_donor_name", "iati_ref": "reporting_org_ref"}),
                  on=["crs_donor_name", "reporting_org_ref"])
    return (ia.groupby("crs_donor_name").budget_usd.sum().rename("iati_forward_usd")
            .reset_index().rename(columns={"crs_donor_name": "country"}))
