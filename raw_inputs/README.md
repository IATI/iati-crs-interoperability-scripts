# Put the raw inputs here

The data preparation notebook (`notebooks/prepare_data.ipynb`) reads its raw
inputs from this folder and builds the processed files into `data/processed`.

You only need this folder if you are building the data yourself. If you already
have the processed parquet files, you can skip the build, drop those files into
`data/processed`, and ignore this folder. See the main `README.md`.

When you are ready to build, this folder should look like this:

```
raw_inputs/
├── CRS.parquet                 (you add this, about 1.18 GB from data explorer)
├── iati-data/                  (you add this, about 13 GB)
│   ├── datasets/               (one folder per publisher, full of XML files)
│   └── reporting-orgs.json
└── DevFi_Classification.xlsx   (already included, do not remove)
```

## The two files you add

| Input | Size | What it is |
|---|---|---|
| `CRS.parquet` | about 1.18 GB | the raw OECD Creditor Reporting System export |
| `iati-data/` | about 13 GB | the bulk IATI download: a `datasets` folder of publisher XML files, plus `reporting-orgs.json` |

## Already included

`DevFi_Classification.xlsx` is a small lookup of OECD DAC codes (donors,
agencies, recipients, sectors, channels). It ships with the folder, so you do not
need to add it. Leave it in place.

## Notes

* Names must match exactly, including capitalisation.
* The `iati-data` folder must contain a `datasets` subfolder and a
  `reporting-orgs.json` file directly inside it.
* This folder is read only during the build. Nothing is written here.
