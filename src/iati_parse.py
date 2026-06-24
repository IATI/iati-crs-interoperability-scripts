"""Parse IATI 2.03 activity XML into tabular activity- and transaction-level rows.

Uses the stdlib ``xml.etree`` parser (no lxml dependency). Produces:
  * one activity row per ``<iati-activity>`` with summary fields, USD-converted
    amounts, and counts of the "richer" IATI elements (results, documents,
    locations, transactions, related activities);
  * one transaction row per ``<transaction>`` for timing / lag / amount analysis.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from . import config, fx

XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"

# IATI transaction-type codes -> our buckets
COMMITMENT_TYPES = {"2"}            # Outgoing Commitment
DISBURSEMENT_TYPES = {"3", "4"}     # Disbursement, Expenditure


def _narrative(parent, tag):
    """Return the English narrative under ``parent/tag`` (or first available)."""
    if parent is None:
        return None
    el = parent.find(tag)
    if el is None:
        return None
    narrs = el.findall("narrative")
    for n in narrs:
        if n.get(XML_LANG, "") == "en" and n.text:
            return n.text.strip()
    for n in narrs:
        if n.text:
            return n.text.strip()
    return None


def _text(parent, tag):
    el = parent.find(tag)
    return el.text.strip() if el is not None and el.text else None


def _year(iso_date):
    if not iso_date or len(iso_date) < 4 or not iso_date[:4].isdigit():
        return None
    return int(iso_date[:4])


def parse_activity(act, default_currency_doc=None):
    """Parse one <iati-activity>. Returns (activity_dict, [transaction_dicts])."""
    default_currency = act.get("default-currency") or default_currency_doc

    rep = act.find("reporting-org")
    reporting_org_ref = rep.get("ref") if rep is not None else None
    reporting_org_type = rep.get("type") if rep is not None else None
    reporting_org_name = _narrative(act, "reporting-org")

    iati_id = _text(act, "iati-identifier")
    title = _narrative(act, "title")

    # Descriptions by type (1=general, 2=objectives, 3=target groups)
    desc_parts, desc_general = [], None
    for d in act.findall("description"):
        dtype = d.get("type", "1")
        for n in d.findall("narrative"):
            if (n.get(XML_LANG, "") in ("en", "")) and n.text:
                txt = n.text.strip()
                desc_parts.append(txt)
                if dtype == "1" and desc_general is None:
                    desc_general = txt
                break
    description = " | ".join(p for p in desc_parts if p) or None

    # Dates: 1=planned start, 2=actual start, 3=planned end, 4=actual end
    start_planned = start_actual = end_planned = end_actual = None
    for de in act.findall("activity-date"):
        t, iso = de.get("type"), de.get("iso-date")
        if t == "1":
            start_planned = iso
        elif t == "2":
            start_actual = iso
        elif t == "3":
            end_planned = iso
        elif t == "4":
            end_actual = iso
    start_date = start_actual or start_planned
    end_date = end_actual or end_planned

    status = (act.find("activity-status").get("code")
              if act.find("activity-status") is not None else None)

    countries = [rc.get("code") for rc in act.findall("recipient-country") if rc.get("code")]
    regions = [rr.get("code") for rr in act.findall("recipient-region") if rr.get("code")]
    sectors = [s.get("code") for s in act.findall("sector")
               if s.get("vocabulary", "1") == "1" and s.get("code")]

    # participating-org by role: 1=Funding, 2=Accountable, 3=Extending, 4=Implementing
    funding_org = extending_org = implementing_org = None
    for po in act.findall("participating-org"):
        role = po.get("role")
        if role == "1" and funding_org is None:
            funding_org = po.get("ref")
        elif role == "3" and extending_org is None:
            extending_org = po.get("ref")
        elif role == "4" and implementing_org is None:
            implementing_org = po.get("ref")

    # other-identifier: A2 = official CRS id, A1 = donor internal id
    crs_id_from_iati = internal_project_id = None
    for oi in act.findall("other-identifier"):
        if oi.get("type") == "A2" and oi.get("ref"):
            crs_id_from_iati = oi.get("ref")
        elif oi.get("type") == "A1" and oi.get("ref"):
            internal_project_id = oi.get("ref")

    # Budgets -> USD
    budget_usd = 0.0
    budget_native = 0.0
    budget_conv_ok = True
    for b in act.findall("budget"):
        v = b.find("value")
        if v is None or not v.text:
            continue
        try:
            amt = float(v.text)
        except ValueError:
            continue
        cur = v.get("currency") or default_currency
        yr = _year(v.get("value-date")) or _year(start_date)
        budget_native += amt
        usd = fx.to_usd(amt, cur, yr)
        if usd is None:
            budget_conv_ok = False
        else:
            budget_usd += usd

    # Transactions
    txns = []
    commitment_usd = disbursement_usd = 0.0
    n_txn = 0
    for tr in act.findall("transaction"):
        tt = tr.find("transaction-type")
        ttype = tt.get("code") if tt is not None else None
        v = tr.find("value")
        if v is None or not v.text:
            continue
        try:
            amt = float(v.text)
        except ValueError:
            continue
        cur = v.get("currency") or default_currency
        td = tr.find("transaction-date")
        iso = (v.get("value-date") or (td.get("iso-date") if td is not None else None))
        yr = _year(iso)
        usd = fx.to_usd(amt, cur, yr)
        n_txn += 1
        if usd is not None:
            if ttype in COMMITMENT_TYPES:
                commitment_usd += usd
            elif ttype in DISBURSEMENT_TYPES:
                disbursement_usd += usd
        txns.append({
            "iati_identifier": iati_id,
            "reporting_org_ref": reporting_org_ref,
            "transaction_type": ttype,
            "value_native": amt,
            "currency": cur,
            "value_usd": usd,
            "transaction_date": iso,
            "transaction_year": yr,
        })

    # Richer-extras counts
    n_results = len(act.findall("result"))
    n_indicators = len(act.findall(".//indicator"))
    n_documents = len(act.findall("document-link"))
    n_locations = len(act.findall("location"))
    n_related = len(act.findall("related-activity"))
    n_participating = len(act.findall("participating-org"))

    activity = {
        "iati_identifier": iati_id,
        "reporting_org_ref": reporting_org_ref,
        "reporting_org_type": reporting_org_type,
        "reporting_org_name": reporting_org_name,
        "title": title,
        "description": description,
        "description_general": desc_general,
        "start_date": start_date,
        "end_date": end_date,
        "start_planned": start_planned,
        "start_actual": start_actual,
        "status_code": status,
        "recipient_countries": ";".join(countries) if countries else None,
        "primary_recipient_country": countries[0] if countries else None,
        "recipient_regions": ";".join(regions) if regions else None,
        "sector_codes": ";".join(sectors) if sectors else None,
        "primary_sector": sectors[0] if sectors else None,
        "budget_usd": budget_usd if budget_native > 0 else None,
        "budget_native": budget_native if budget_native > 0 else None,
        "budget_conv_ok": budget_conv_ok,
        "commitment_usd": commitment_usd or None,
        "disbursement_usd": disbursement_usd or None,
        "default_currency": default_currency,
        "default_flow_type": (act.find("default-flow-type").get("code")
                              if act.find("default-flow-type") is not None else None),
        "default_finance_type": (act.find("default-finance-type").get("code")
                                 if act.find("default-finance-type") is not None else None),
        "collaboration_type": (act.find("collaboration-type").get("code")
                               if act.find("collaboration-type") is not None else None),
        "humanitarian": act.get("humanitarian", ""),
        "last_updated": act.get("last-updated-datetime", ""),
        "funding_org_ref": funding_org,
        "extending_org_ref": extending_org,
        "implementing_org_ref": implementing_org,
        "crs_id_from_iati": crs_id_from_iati,
        "internal_project_id": internal_project_id,
        "n_transactions": n_txn,
        "n_results": n_results,
        "n_indicators": n_indicators,
        "n_documents": n_documents,
        "n_locations": n_locations,
        "n_related_activities": n_related,
        "n_participating_orgs": n_participating,
    }
    return activity, txns


def _find_activities(root):
    acts = root.findall("iati-activity")
    if acts:
        return acts
    # Namespace fallback (rare): match by local-name
    return [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == "iati-activity"]


def parse_file(filepath):
    """Parse one XML file -> (activities, transactions). Empty on any parse error."""
    try:
        root = ET.parse(filepath).getroot()
    except Exception:
        return [], []
    default_currency_doc = root.get("default-currency")
    activities, transactions = [], []
    for a in _find_activities(root):
        act, txns = parse_activity(a, default_currency_doc)
        activities.append(act)
        transactions.extend(txns)
    return activities, transactions


def stream_parse_batches(datasets_dir: Path = None, show_progress: bool = True,
                         batch_publishers: int = 120,
                         max_buffer_acts: int = 250_000,
                         max_buffer_txns: int = 1_500_000):
    """Yield (activities_df, transactions_df) in memory-bounded batches.

    Flushes a batch whenever we've accumulated ``batch_publishers`` folders OR the
    row buffers exceed the size caps (so a few very large publishers can't blow up RAM).
    """
    datasets_dir = datasets_dir or config.DATASETS_DIR
    folders = sorted(d for d in datasets_dir.iterdir() if d.is_dir())
    buf_a, buf_t = [], []
    pubcount = 0
    it = tqdm(folders, desc="Parsing IATI publishers") if show_progress else folders
    for folder in it:
        publisher = folder.name
        for xml_file in folder.glob("*.xml"):
            if xml_file.name.endswith("-org.xml"):
                continue  # organisation files carry no activities
            acts, txns = parse_file(xml_file)
            for a in acts:
                a["publisher_folder"] = publisher
                a["source_file"] = xml_file.name
            for t in txns:
                t["publisher_folder"] = publisher
            buf_a.extend(acts)
            buf_t.extend(txns)
        pubcount += 1
        if (pubcount >= batch_publishers or len(buf_a) >= max_buffer_acts
                or len(buf_t) >= max_buffer_txns):
            yield pd.DataFrame(buf_a), pd.DataFrame(buf_t)
            buf_a, buf_t, pubcount = [], [], 0
    if buf_a:
        yield pd.DataFrame(buf_a), pd.DataFrame(buf_t)


def combine_parquet_parts(parts_dir: Path, out_path: Path) -> int:
    """Stream-combine all parquet part files in ``parts_dir`` into one parquet.

    Uses pyarrow datasets so peak memory stays at one row-batch. Returns row count.
    """
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    parts = sorted(Path(parts_dir).glob("*.parquet"))
    if not parts:
        return 0
    dataset = ds.dataset([str(p) for p in parts], format="parquet")
    writer = None
    n = 0
    for batch in dataset.to_batches():
        if batch.num_rows == 0:
            continue
        if writer is None:
            writer = pq.ParquetWriter(str(out_path), batch.schema)
        writer.write_batch(batch)
        n += batch.num_rows
    if writer is not None:
        writer.close()
    return n
