"""Bridge IATI activities to CRS donors/agencies.

Three mechanisms, strongest first:
  1. ``XM-DAC-{donor}-{agency}`` reporting-org refs decode directly to CRS codes.
  2. Fallback: reporting-orgs.json ``hq_country`` (ISO2) -> CRS donor via the
     Provider sheet ISO2.
  3. ``other-identifier`` A2 refs match CRS ``crs_id`` (after stripping trailing 'z').
"""
from __future__ import annotations

import json

import pandas as pd

from . import classification, config


def load_reporting_orgs() -> pd.DataFrame:
    with open(config.REPORTING_ORGS_JSON) as f:
        data = json.load(f)
    return pd.DataFrame(data["reporting_orgs"])


def extract_dac_codes(ref):
    """('XM-DAC-5-52') -> (5, 52); ('XM-DAC-5') -> (5, None); else (None, None)."""
    if not isinstance(ref, str) or not ref.startswith("XM-DAC-"):
        return None, None
    parts = ref[len("XM-DAC-"):].split("-")
    try:
        donor = int(parts[0])
    except (ValueError, IndexError):
        return None, None
    agency = None
    if len(parts) >= 2:
        try:
            agency = int(parts[1])
        except ValueError:
            agency = None
    return donor, agency


def add_crs_mapping(iati: pd.DataFrame) -> pd.DataFrame:
    """Add crs_donor_code/name/iso3 and crs_agency_code/name + hq_country to IATI.

    Mutates a copy and returns it.
    """
    iati = iati.copy()
    orgs = load_reporting_orgs()
    prov = classification.provider_lookup()
    agencies = classification.agency_lookup()

    # --- (1) XM-DAC decode -------------------------------------------------
    decoded = iati["reporting_org_ref"].apply(lambda r: pd.Series(extract_dac_codes(r)))
    iati["crs_donor_code"] = decoded[0]
    iati["crs_agency_code"] = decoded[1]

    # --- (2) hq_country fallback for donor ---------------------------------
    ref_to_hq = orgs.set_index("iati_identifier")["hq_country"].to_dict()
    short_to_hq = orgs.set_index("short_name")["hq_country"].to_dict()
    iati["hq_country"] = iati["reporting_org_ref"].map(ref_to_hq)
    miss = iati["hq_country"].isna()
    iati.loc[miss, "hq_country"] = iati.loc[miss, "publisher_folder"].map(short_to_hq)

    iso2_to_donor = prov.dropna(subset=["donor_iso2"]).set_index("donor_iso2")["donor_code"].to_dict()
    fallback_donor = iati["hq_country"].map(iso2_to_donor)
    iati["crs_donor_code"] = iati["crs_donor_code"].fillna(fallback_donor)

    # --- Donor names/iso from Provider sheet -------------------------------
    donor_name = prov.set_index("donor_code")["donor_name_dac"].to_dict()
    donor_iso3 = prov.set_index("donor_code")["donor_iso3"].to_dict()
    iati["crs_donor_name"] = iati["crs_donor_code"].map(donor_name)
    iati["crs_donor_iso3"] = iati["crs_donor_code"].map(donor_iso3)

    # --- Agency names: keyed by (donor_code, agency_code) since agency codes
    #     are reused across donors. Mapping on agency_code alone is ambiguous. ---
    iati["crs_donor_code"] = pd.to_numeric(iati["crs_donor_code"], errors="coerce").astype("float64")
    iati["crs_agency_code"] = pd.to_numeric(iati["crs_agency_code"], errors="coerce").astype("float64")
    agmap = (agencies.dropna(subset=["agency_code"])
             .drop_duplicates(["donor_code", "agency_code"])
             [["donor_code", "agency_code", "agency_name_dac"]]
             .rename(columns={"donor_code": "crs_donor_code",
                              "agency_code": "crs_agency_code",
                              "agency_name_dac": "crs_agency_name"}))
    agmap["crs_donor_code"] = agmap["crs_donor_code"].astype("float64")
    agmap["crs_agency_code"] = agmap["crs_agency_code"].astype("float64")
    iati = iati.merge(agmap, on=["crs_donor_code", "crs_agency_code"], how="left")

    return iati


def clean_crs_id(series: pd.Series) -> pd.Series:
    """CRS crs_id like '1973009934z' -> '1973009934' for A2 matching."""
    return series.astype("string").str.rstrip("z")


def add_a2_match(iati: pd.DataFrame, crs: pd.DataFrame) -> pd.DataFrame:
    """Flag IATI rows whose A2 CRS id matches a real CRS record."""
    iati = iati.copy()
    crs_ids = set(clean_crs_id(crs["crs_id"]).dropna().unique())
    iati["crs_id_matched"] = iati["crs_id_from_iati"].isin(crs_ids)
    return iati
