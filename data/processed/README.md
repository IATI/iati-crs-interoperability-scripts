# The processed data folder

The analysis notebooks (`00` through `07`) read their data from this folder.
There are two ways to fill it.

## Option A. Build it yourself (the main path)

Place the raw inputs in the `raw_inputs` folder (see `raw_inputs/README.md`),
then run `notebooks/prepare_data.ipynb` once. It writes all of the files below
into this folder. This is the recommended path and the reason the build code is
included.

## Option B. Use processed files you already have

If you were given the processed parquet files directly, copy these five into this
folder and skip the build:

```
data/processed/
├── CRS_enriched.parquet
├── IATI_activities.parquet
├── iati_enrichment_fields.parquet
├── iati_other_identifiers.parquet
└── crs_iati_links_all.parquet
```

## What ends up here

The five files the analysis needs:

| File | Built from | Used by |
|---|---|---|
| `CRS_enriched.parquet` | `CRS.parquet` | every notebook |
| `IATI_activities.parquet` | the IATI XML | every notebook |
| `iati_enrichment_fields.parquet` | the IATI XML | enrichment and policy marker charts |
| `iati_other_identifiers.parquet` | the IATI XML | the identifier handshake |
| `crs_iati_links_all.parquet` | the matching pipeline | extra confirmed links |

The build also writes some helper files here (the `class_*.parquet` lookups,
`CRS_enriched_full.parquet` and `IATI_transactions.parquet`). They are normal
intermediate outputs and can be left in place.

## Notes

* Names must match exactly, including capitalisation.
* After this folder is filled, run notebook `00` first. It reads these files
  once, keeps only the four focus countries (Denmark, Germany, Netherlands,
  United States) and writes small fast copies into the `cache` folder.
