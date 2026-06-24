"""Approximate currency conversion to USD using static annual-average rates.

Rates are USD per 1 unit of the listed currency (so usd = value * rate).
These are annual averages for the major donor currencies; they are an
approximation and the analysis treats project counts/timing as primary evidence
and amounts as supporting. Conversion coverage is tracked so the report can
state what fraction of IATI amounts were convertible.
"""
from __future__ import annotations

import pandas as pd

# USD per 1 unit of currency, by year. Major donor currencies 2015-2025.
_RATES: dict[str, dict[int, float]] = {
    "USD": {y: 1.0 for y in range(2010, 2027)},
    "EUR": {2015: 1.11, 2016: 1.11, 2017: 1.13, 2018: 1.18, 2019: 1.12, 2020: 1.14,
            2021: 1.18, 2022: 1.05, 2023: 1.08, 2024: 1.08, 2025: 1.08},
    "GBP": {2015: 1.53, 2016: 1.36, 2017: 1.29, 2018: 1.33, 2019: 1.28, 2020: 1.28,
            2021: 1.38, 2022: 1.24, 2023: 1.24, 2024: 1.28, 2025: 1.28},
    "JPY": {2015: 0.00826, 2016: 0.0092, 2017: 0.0089, 2018: 0.00906, 2019: 0.00917,
            2020: 0.00937, 2021: 0.00911, 2022: 0.00763, 2023: 0.00712, 2024: 0.0066,
            2025: 0.0066},
    "CAD": {2015: 0.783, 2016: 0.755, 2017: 0.771, 2018: 0.772, 2019: 0.754, 2020: 0.746,
            2021: 0.798, 2022: 0.768, 2023: 0.741, 2024: 0.730, 2025: 0.72},
    "AUD": {2015: 0.752, 2016: 0.744, 2017: 0.767, 2018: 0.748, 2019: 0.695, 2020: 0.690,
            2021: 0.751, 2022: 0.694, 2023: 0.664, 2024: 0.660, 2025: 0.65},
    "CHF": {2015: 1.04, 2016: 1.016, 2017: 1.016, 2018: 1.022, 2019: 1.006, 2020: 1.065,
            2021: 1.094, 2022: 1.047, 2023: 1.113, 2024: 1.13, 2025: 1.13},
    "SEK": {2015: 0.1186, 2016: 0.117, 2017: 0.117, 2018: 0.115, 2019: 0.106, 2020: 0.109,
            2021: 0.117, 2022: 0.099, 2023: 0.094, 2024: 0.094, 2025: 0.095},
    "NOK": {2015: 0.124, 2016: 0.119, 2017: 0.121, 2018: 0.123, 2019: 0.114, 2020: 0.106,
            2021: 0.116, 2022: 0.104, 2023: 0.095, 2024: 0.093, 2025: 0.093},
    "DKK": {2015: 0.149, 2016: 0.149, 2017: 0.152, 2018: 0.158, 2019: 0.150, 2020: 0.153,
            2021: 0.159, 2022: 0.142, 2023: 0.145, 2024: 0.145, 2025: 0.145},
    "NZD": {2019: 0.659, 2020: 0.649, 2021: 0.707, 2022: 0.635, 2023: 0.614, 2024: 0.61, 2025: 0.60},
    "INR": {2019: 0.0142, 2020: 0.0135, 2021: 0.0135, 2022: 0.0127, 2023: 0.0121, 2024: 0.012, 2025: 0.0117},
    "ZAR": {2019: 0.069, 2020: 0.061, 2021: 0.068, 2022: 0.061, 2023: 0.054, 2024: 0.0545, 2025: 0.054},
}

_MIN_YEAR = 2015
_MAX_YEAR = 2025


def to_usd(value, currency, year):
    """Convert ``value`` in ``currency`` for ``year`` to USD.

    Returns None when value/currency missing or the currency is unsupported.
    Years outside the table are clamped to the nearest available year.
    """
    if value is None or pd.isna(value) or not currency:
        return None
    cur = str(currency).upper().strip()
    table = _RATES.get(cur)
    if table is None:
        return None
    if year is None or pd.isna(year):
        year = _MAX_YEAR
    y = int(year)
    if y not in table:
        y = min(max(y, _MIN_YEAR), _MAX_YEAR)
        # find nearest available year in this currency's table
        if y not in table:
            yrs = sorted(table)
            y = min(yrs, key=lambda yy: abs(yy - int(year)))
    return float(value) * table[y]


def supported_currencies() -> set[str]:
    return set(_RATES)
