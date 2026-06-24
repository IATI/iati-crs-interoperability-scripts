"""Load the DevFi_Classification.xlsx lookup sheets and build DAC code maps.

The single most important output for cross-dataset comparison is the DAC sector
grouping, which lets us put CRS purpose codes and IATI DAC sectors on the same axis.
"""
from __future__ import annotations

import functools

import pandas as pd

from . import config

# Broad DAC sector groups, keyed by the leading digit of the 3-digit sector code.
DAC_GROUPS = {
    "1": "I. Social Infrastructure & Services",
    "2": "II. Economic Infrastructure & Services",
    "3": "III. Production Sectors",
    "4": "IV. Multisector / Cross-cutting",
    "5": "V. Commodity Aid / General Programme Assistance",
    "6": "VI. Action Relating to Debt",
    "7": "VII. Humanitarian Aid",
    "8": "VIII. Other / Administrative",
    "9": "IX. Unallocated / Unspecified",
}


def dac_group(code) -> str | None:
    """Map a DAC purpose/sector code (3- or 5-digit) to its broad group."""
    if pd.isna(code):
        return None
    try:
        s = str(int(float(code)))
    except (ValueError, TypeError):
        return None
    if not s or not s[0].isdigit():
        return None
    return DAC_GROUPS.get(s[0], "IX. Unallocated / Unspecified")


def sector3(code):
    """Reduce a 5-digit DAC purpose code to its 3-digit sector code.

    3-digit codes pass through unchanged. Returns a nullable Int.
    """
    if pd.isna(code):
        return None
    try:
        i = int(float(code))
    except (ValueError, TypeError):
        return None
    s = str(i)
    if len(s) >= 4:          # 5-digit purpose code -> first 3 digits
        return int(s[:3])
    return i                  # already a 3-digit (or shorter) sector code


@functools.lru_cache(maxsize=1)
def load_sheets() -> dict[str, pd.DataFrame]:
    """Read all classification sheets we use, once."""
    xls = pd.ExcelFile(config.DEVFI_XLSX)
    return {
        "providers": pd.read_excel(xls, sheet_name="Provider"),
        "agencies": pd.read_excel(xls, sheet_name="Provider Agency"),
        "recipients": pd.read_excel(xls, sheet_name="Recipient"),
        "purpose": pd.read_excel(xls, sheet_name="Purpose code"),
        "channel": pd.read_excel(xls, sheet_name="Channel of delivery"),
        "flow": pd.read_excel(xls, sheet_name="Type of flow"),
        "finance": pd.read_excel(xls, sheet_name="Financing instrument"),
    }


@functools.lru_cache(maxsize=1)
def purpose_name_map() -> dict[int, str]:
    """code -> English name, covering both 3-digit sectors and 5-digit purposes."""
    pc = load_sheets()["purpose"][["code", "code name e"]].dropna(subset=["code"])
    return {int(c): str(n) for c, n in zip(pc["code"], pc["code name e"])}


def _sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce mixed-type object columns (e.g. Purpose code's 'Parent code', which
    mixes ints and '') to clean strings so pyarrow can serialize them."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].map(
                lambda x: None if (x is None or x == "" or (isinstance(x, float) and pd.isna(x)))
                else str(x)
            )
    return df


def save_classification_tables() -> dict[str, int]:
    """Persist the lookup sheets as parquet for downstream notebooks. Returns row counts."""
    sheets = load_sheets()
    counts = {}
    for name, df in sheets.items():
        out = config.DATA_DIR / f"class_{name}.parquet"
        _sanitize_for_parquet(df).to_parquet(out, index=False)
        counts[name] = len(df)
    return counts


def provider_lookup() -> pd.DataFrame:
    """Provider sheet trimmed to the join columns used to enrich CRS donors."""
    p = load_sheets()["providers"]
    return (
        p[["code", "code name e", "ISO2", "ISO3", "Type", "Acronym e"]]
        .rename(columns={
            "code": "donor_code",
            "code name e": "donor_name_dac",
            "ISO2": "donor_iso2",
            "ISO3": "donor_iso3",
            "Type": "donor_type",
            "Acronym e": "donor_acronym",
        })
    )


def recipient_lookup() -> pd.DataFrame:
    r = load_sheets()["recipients"]
    return (
        r[["Recipient code", "ISO2", "ISO3", "DAC_IncomeGroup",
           "Income Group name e", "Region (EN)", "SIDS", "LandLocked", "FragileState"]]
        .rename(columns={
            "Recipient code": "recipient_code",
            "ISO2": "recipient_iso2",
            "ISO3": "recipient_iso3",
            "Income Group name e": "recipient_incomegroup",
            "Region (EN)": "recipient_region",
        })
    )


def agency_lookup() -> pd.DataFrame:
    a = load_sheets()["agencies"]
    return (
        a[["Agency code", "Agency name (EN)", "Donorcode", "Donorname (EN)",
           "Agency Type", "AgencyTypeName (EN)"]]
        .rename(columns={
            "Agency code": "agency_code",
            "Agency name (EN)": "agency_name_dac",
            "Donorcode": "donor_code",
            "Donorname (EN)": "donor_name_dac",
            "Agency Type": "agency_type_code",
            "AgencyTypeName (EN)": "agency_type_name",
        })
    )
