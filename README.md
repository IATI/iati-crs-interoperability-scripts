# Linking IATI and CRS — notebooks for share

This folder is a self contained copy of the analysis behind the note
*Interoperability of data systems: Linking IATI and CRS*. It contains everything
needed to reproduce the figures and tables on your own machine: the notebooks,
the supporting Python code, the data preparation pipeline, and the reference
outputs.

The analysis compares two reporting systems, the OECD Creditor Reporting System
(CRS) and the International Aid Transparency Initiative (IATI), across four focus
countries: Denmark, Germany, Netherlands and the United States.

## What is in this folder

```
notebooks for share/
├── README.md              ← you are reading it
├── requirements.txt       ← the Python packages to install
├── raw_inputs/            ← you place the raw CRS.parquet and iati-data here
├── data/
│   └── processed/         ← the prepared data the analysis reads (built or supplied)
├── report_lib/            ← the analysis library the notebooks import
├── src/                   ← the engine and the data build pipeline
├── notebooks/             ← the notebooks to run, numbered in run order
├── outputs/
│   ├── figures/           ← reference figures, so you can compare your results
│   └── tables/            ← reference tables, same purpose
└── cache/                 ← starts empty, filled automatically by notebook 00
```

You do not need to edit any code. The notebooks find this folder automatically,
wherever you put it on your computer.

## The short version

1. Install the Python packages.
2. Get the data into `data/processed`, either by building it from the raw inputs
   or by copying in processed files you already have.
3. Run the notebooks in order: `prepare_data` (only if you are building),
   then `00`, then `01` through `07`.

The rest of this file explains each step.

## Step 1. Install Python and the packages

You need Python 3.10 or newer. From inside this folder, it is cleanest to make a
fresh environment and install the packages into it.

On macOS or Linux:

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Step 2. Get the data ready

There are two ways to fill `data/processed`. Pick one.

### Option A. Build the data from the raw inputs (the main path)

Use this if you have the raw sources: the CRS export and the IATI bulk download.

1. Put the raw inputs in the `raw_inputs` folder. It should look like this:

   ```
   raw_inputs/
   ├── CRS.parquet                 (you add this, about 1.18 GB)
   ├── iati-data/                  (you add this, about 13 GB)
   │   ├── datasets/               (one folder per publisher, full of XML files)
   │   └── reporting-orgs.json
   └── DevFi_Classification.xlsx   (already included)
   ```

   The file `raw_inputs/README.md` describes these in more detail.

2. Open and run `notebooks/prepare_data.ipynb` once, top to bottom. It builds
   every file the analysis needs into `data/processed`.

   Please note this build is heavy. It reads the full CRS file and parses about
   12,700 IATI XML files, then runs the matching pipeline. Expect it to run for a
   long time and to use several gigabytes of memory. A machine with 16 GB of RAM
   or more is recommended. Let each cell finish before starting the next.

### Option B. Use processed files you already have

If you were given the processed parquet files directly, copy these five into
`data/processed` and skip the build:

```
data/processed/
├── CRS_enriched.parquet
├── IATI_activities.parquet
├── iati_enrichment_fields.parquet
├── iati_other_identifiers.parquet
└── crs_iati_links_all.parquet
```

The file `data/processed/README.md` lists what each one is.

## Step 3. Run the analysis notebooks in order

Start Jupyter from inside this folder:

```
jupyter lab
```

Then run the notebooks in this order. Notebook 00 must run first, because it
prepares the fast cached data that the others rely on.

| Order | Notebook | What it builds |
|---|---|---|
| first | `prepare_data` | Builds `data/processed` from the raw inputs. Skip if you used Option B |
| 1 | `00_setup_focus_cache` | Reads the prepared data once, keeps the four focus countries, writes fast copies into `cache` |
| 2 | `01_section2_reporter_mapping` | Figures 1 to 4, the reporter and identifier tables, the agency crosswalks |
| 3 | `02_section3_descriptions` | Figures 5 to 7, the field availability and readability tables |
| 4 | `03_section3_enrichment` | Figures 8 to 10, the enrichment and policy marker tables |
| 5 | `04_section3_timeliness` | Figures 11 to 13, the timeliness scorecard |
| 6 | `06_agency_volume` | Figures 14 to 16, agency coverage and matched volume |
| 7 | `07_forecast` | Figure 17, the next year forecast |

Inside each notebook you can run all cells from top to bottom (in Jupyter, the
menu option Run, then Run All Cells).

## Where your results appear

* New figures are written to `outputs/figures` as both `.png` and `.svg`.
* New tables are written to `outputs/tables` as `.csv`.
* The cached data is written to `cache` by notebook 00.

The reference figures and tables already in `outputs` were produced from the same
code, so you can open them side by side to confirm your run matches.

## Good to know

* The two slow steps are `prepare_data` (parsing all the IATI XML) and notebook
  03 (it reads the full raw CRS file for one chart). Everything else is quick
  because it loads from `cache`.
* Run `prepare_data` only once. Run notebook 00 again only if the data changes.
  Otherwise the cache is reused.
* The numbering skips 05. That notebook only assembled the final Word document
  and is not part of the analysis, so it was left out of this share.
* If a notebook cannot find the data, check that the files sit in the right
  folder (`data/processed` for the prepared files, `raw_inputs` for the raw ones)
  and that the names match exactly, capitalisation included.
