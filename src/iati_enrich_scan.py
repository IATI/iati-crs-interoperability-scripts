"""Additive scan of IATI XML for enrichment fields the activity parse dropped:
policy markers, SDG goal/target sector tags, document categories, and all
vocabulary=1 sectors (for multi-sector richness).

Mirrors ``src/iati_otherids.py``: stdlib ElementTree, namespace-tolerant, pinned
all-string parquet schema (so all-None batches don't break the writer). Output is
a long table (iati_identifier, kind, code, sig, publisher_folder) with ``kind`` in
{marker, sdg_goal, sdg_target, doc_cat, sector1}.
"""
from __future__ import annotations
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from . import config


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]  # strip namespace if present


def scan_xml_bytes(data: bytes, publisher_folder: str) -> list[dict]:
    """Parse one XML blob; one row per enrichment element."""
    rows: list[dict] = []
    root = ET.fromstring(data)
    for act in root.iter():
        if _local(act.tag) != "iati-activity":
            continue
        iid = None
        for child in act:
            if _local(child.tag) == "iati-identifier":
                iid = (child.text or "").strip()
                break
        if not iid:
            continue
        for ch in act:
            t = _local(ch.tag)
            if t == "sector":
                voc = ch.get("vocabulary") or "1"
                code = ch.get("code")
                if not code:
                    continue
                kind = {"1": "sector1", "7": "sdg_goal", "8": "sdg_target"}.get(voc)
                if kind:
                    rows.append(_row(iid, kind, code, "", publisher_folder))
            elif t == "policy-marker":
                if (ch.get("vocabulary") or "1") != "1":
                    continue  # only OECD-DAC markers compare to CRS
                code = ch.get("code")
                if code:
                    rows.append(_row(iid, "marker", code, ch.get("significance") or "", publisher_folder))
            elif t == "document-link":
                for sub in ch:
                    if _local(sub.tag) == "category" and sub.get("code"):
                        rows.append(_row(iid, "doc_cat", sub.get("code"), "", publisher_folder))
    return rows


def _row(iid, kind, code, sig, publisher_folder) -> dict:
    return {"iati_identifier": iid, "kind": kind, "code": code,
            "sig": sig, "publisher_folder": publisher_folder}


def scan_file(path: Path, publisher_folder: str) -> list[dict]:
    try:
        return scan_xml_bytes(path.read_bytes(), publisher_folder)
    except ET.ParseError:
        return []


def pivot_enrichment(long_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse to one row per activity with per-kind aggregates."""
    def _codes(mask):
        sub = long_df[mask]
        return sub.groupby("iati_identifier")["code"].apply(lambda x: sorted(set(x)))

    out = {
        "marker_present": _codes(long_df["kind"] == "marker"),
        "marker_principal": _codes((long_df["kind"] == "marker") & long_df["sig"].isin(["1", "2"])),
        "sdg_goals": _codes(long_df["kind"] == "sdg_goal"),
        "doc_categories": _codes(long_df["kind"] == "doc_cat"),
        "n_sectors_voc1": long_df[long_df["kind"] == "sector1"].groupby("iati_identifier")["code"].nunique(),
    }
    piv = pd.DataFrame(out)
    for c in ("marker_present", "marker_principal", "sdg_goals", "doc_categories"):
        if c not in piv:
            piv[c] = pd.Series(dtype=object)
        piv[c] = piv[c].apply(lambda v: v if isinstance(v, list) else [])
    if "n_sectors_voc1" not in piv:
        piv["n_sectors_voc1"] = 0
    piv["n_sectors_voc1"] = piv["n_sectors_voc1"].fillna(0).astype(int)
    return piv.reset_index()


_SCHEMA = pa.schema([
    ("iati_identifier", pa.string()),
    ("kind", pa.string()),
    ("code", pa.string()),
    ("sig", pa.string()),
    ("publisher_folder", pa.string()),
])


def build(datasets_dir: Path | None = None, out_path: Path | None = None,
          show_progress: bool = True) -> int:
    """Scan all publisher folders, write the long parquet, return row count."""
    datasets_dir = datasets_dir or config.IATI_DATASETS_DIR
    out_path = Path(out_path or config.IATI_ENRICH_FIELDS)
    if out_path.exists():
        out_path.unlink()
    files = sorted(Path(datasets_dir).rglob("*.xml"))
    if show_progress:
        try:
            from tqdm import tqdm
            files = tqdm(files, desc="enrichment scan")
        except ImportError:
            pass
    writer = pq.ParquetWriter(str(out_path), _SCHEMA)
    total = 0
    try:
        for fp in files:
            rows = scan_file(fp, fp.parent.name)
            if not rows:
                continue
            writer.write_table(pa.Table.from_pylist(rows, schema=_SCHEMA))
            total += len(rows)
    finally:
        writer.close()
    return total
