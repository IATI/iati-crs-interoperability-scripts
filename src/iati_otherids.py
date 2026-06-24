"""Additive scan of IATI XML to recover *all* other-identifiers (incl. A9 and
IATI 1.0x CRS-owner refs) that the original activity parse dropped.

Two schemas are handled:
  * 2.0x: <other-identifier ref="..." type="A1|A2|A9|..."/>
  * 1.0x: <other-identifier owner-ref="CRS" owner-name="OECD DAC CRS">TEXT</other-identifier>

Output: long table (iati_identifier, oi_type, oi_ref, oi_kind, publisher_folder)
and a per-activity pivot with candidate lists for matching layers.
"""
from __future__ import annotations
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from . import config

CRS_TOKENS = ("crs", "oecd dac crs", "oecd")


def classify_other_id(oi_type, owner_ref, owner_name) -> str:
    """Map an other-identifier to a matching role: 'crsid' | 'donorref' | 'projref' | 'other'."""
    t = (oi_type or "").strip().upper()
    if t == "A2":
        return "crsid"
    if t == "A1":
        return "donorref"
    if t == "A9":
        return "projref"
    # IATI 1.0x has no type attribute; infer from owner.
    owner = f"{owner_ref or ''} {owner_name or ''}".strip().lower()
    if any(tok in owner for tok in CRS_TOKENS):
        return "crsid"
    if owner:  # a non-CRS owner reference -> donor/project reference
        return "projref"
    return "other"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]  # strip namespace if present


def scan_xml_bytes(data: bytes, publisher_folder: str) -> list[dict]:
    """Parse one XML blob, return one dict per other-identifier."""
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
        for oi in act:
            if _local(oi.tag) != "other-identifier":
                continue
            oi_type = oi.get("type")
            ref = oi.get("ref")
            if not ref:  # 1.0x form: ref lives in element text
                ref = (oi.text or "").strip() or None
            owner_ref = oi.get("owner-ref")
            owner_name = oi.get("owner-name")
            if owner_ref is None or owner_name is None:  # 2.0x nested <owner-org>
                for sub in oi:
                    if _local(sub.tag) == "owner-org":
                        owner_ref = owner_ref if owner_ref is not None else sub.get("ref")
                        if owner_name is None:
                            for nar in sub:
                                if _local(nar.tag) == "narrative" and (nar.text or "").strip():
                                    owner_name = nar.text.strip()
                                    break
            if not ref:
                continue
            rows.append({
                "iati_identifier": iid,
                "oi_type": oi_type,
                "oi_ref": ref,
                "oi_kind": classify_other_id(oi_type, owner_ref, owner_name),
                "publisher_folder": publisher_folder,
            })
    return rows


def scan_file(path: Path, publisher_folder: str) -> list[dict]:
    try:
        return scan_xml_bytes(path.read_bytes(), publisher_folder)
    except ET.ParseError:
        return []  # skip malformed files (same tolerance as the main parser)


def pivot_other_ids(long_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse long rows to one row per activity with candidate lists per kind."""
    out = {}
    for kind in ("crsid", "donorref", "projref"):
        sub = long_df[long_df.oi_kind == kind]
        s = sub.groupby("iati_identifier")["oi_ref"].apply(lambda x: list(dict.fromkeys(x)))
        out[f"{kind}_candidates"] = s
    piv = pd.DataFrame(out)
    for c in ("crsid_candidates", "donorref_candidates", "projref_candidates"):
        if c not in piv:
            piv[c] = pd.Series(dtype=object)
        piv[c] = piv[c].apply(lambda v: v if isinstance(v, list) else [])
    return piv.reset_index()


# Fixed schema: pin every column to string so batches where a column is all-None
# (e.g. a 1.0x-only publisher with no `type` attribute) don't break the writer
# with an inferred `null`-typed column.
_OI_SCHEMA = pa.schema([
    ("iati_identifier", pa.string()),
    ("oi_type", pa.string()),
    ("oi_ref", pa.string()),
    ("oi_kind", pa.string()),
    ("publisher_folder", pa.string()),
])


def build(datasets_dir: Path | None = None, out_path: Path | None = None,
          show_progress: bool = True) -> int:
    """Scan all publisher folders, write the long parquet, return row count."""
    datasets_dir = datasets_dir or config.IATI_DATASETS_DIR
    out_path = out_path or config.IATI_OTHER_IDS
    out_path = Path(out_path)
    if out_path.exists():
        out_path.unlink()
    files = sorted(Path(datasets_dir).rglob("*.xml"))
    if show_progress:
        try:
            from tqdm import tqdm
            files = tqdm(files, desc="other-id scan")
        except ImportError:
            pass
    writer = pq.ParquetWriter(str(out_path), _OI_SCHEMA)
    total = 0
    try:
        for fp in files:
            publisher = fp.parent.name
            rows = scan_file(fp, publisher)
            if not rows:
                continue
            tbl = pa.Table.from_pylist(rows, schema=_OI_SCHEMA)
            writer.write_table(tbl)
            total += len(rows)
    finally:
        writer.close()
    return total
