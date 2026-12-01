# Preprocessing Engine

Raw SIMA data → gated, filtered, normalized, spherized, UMAP-ready CSV.

Sits upstream of all analysis engines (UMAP, Curated). When data passes through here, all filter stubs in those engines stay **off**.

---

## Pipeline position

```
Cells 0a/0b    — plate map setup (run once per plate layout)
      ↓
Cell 1         — pick input: raw experiment folder or pre-combined TSV
      ↓
Cells 3–6b     — gate → clean → normalize → filter → spherize
      ↓
Cell 7         — export
      ↓
data/preprocessed/   ← preprocessed CSV + run_info JSON/TXT
      ↓
UMAP_Engine / Curated_Engine
```

---

## Requirements

Conda env: `work`

```
pip install pandas numpy scipy plotly openpyxl
```

**One setting to change after cloning:** `PROJECT_ROOT` in Cell 1, pointed at wherever this repository lives. Every
other path is derived from it.

---

## Folder structure

Relative to the repository root:

```
<repo root>/
├── data/                  ← not tracked; create locally
│   ├── raw/               ← experiment subfolders of SIMA .txt files (one per well)
│   ├── maps/              ← plate map .xlsx templates + converted _Metadata.csv files
│   ├── combined/          ← intermediate combined TSV (optional)
│   └── preprocessed/      ← final CSV + run_info JSON/TXT → all downstream engines
└── Preprocessing_Engine/
    ├── preprocessing_engine.ipynb
    └── README.md
```

---

## Input

**Raw mode** — an experiment subfolder in `data/raw/` containing SIMA `.txt` files (one per well). A matching `{name}_Metadata.csv` must exist in `data/maps/` (generate with Cells 0a/0b).

**Stain names** — while filling in the plate map, add a **Channels | Stain** block under the well grid (same sheet, one row per channel, e.g. `Alexa 488 | Phalloidin`). This engine doesn't need it, but the downstream engines read it to label plots with the stain each channel carried in this experiment. Without it they show plain channel names.

**Combined mode** — a pre-combined `.tsv` in `data/combined/` saved by a previous run of this notebook. Labels already merged in — skips straight to filtering.

---

## Workflow

| Cell | Purpose | Re-runnable? |
|------|---------|--------------|
| 0a | Plate map — generate blank 8×12 Excel grid template | Run once per plate layout |
| 0b | Plate map — scan `data/raw/`, auto-match template, convert → `{name}_Metadata.csv` | Run once per plate layout |
| 1 | Entry point — numbered list of available inputs, pick one | Run first always |
| 2 | Config — all parameters in one place | Edit then re-run downstream cells |
| 3 | Load / Combine + data profile | Re-run after changing input |
| 3b | Transfection gate — filter by 568 fluorescence (min + max histogram) | Re-run to adjust thresholds |
| 4 | Duplicate detection → NaN feature filter → row NaN drop | Re-run to change thresholds |
| 5 | MAD z-score normalization (mock-anchored, per-plate) | Re-run to change anchor |
| 6 | Variance filter + Correlation filter (mock-anchored, slow) | Re-run to change threshold |
| 6b | Spherize — ZCA-cor whitening (mock-anchored, optional) | Re-run to enable/disable |
| 7 | Export — preprocessed CSV + run_info JSON + TXT receipt | Re-run after any change |

**Step order rationale:** Gate (3b) runs on raw data — the threshold is a raw intensity value and the mock anchor must be transfected-only. NaN filter (4) runs before normalization — missing features corrupt mock anchor statistics. Variance and correlation filters (6) run after normalization — on raw data, features like SER texture have small absolute values and would be incorrectly dropped by a fixed variance threshold. Spherize (6b) runs after correlation filtering — it whitens the already-cleaned feature space using the mock covariance structure.

---

## Key parameters

### Cell 2 — Experiment

| Parameter | Default | Notes |
|-----------|---------|-------|
| `EXPERIMENT_ALIAS` | `""` | Prefix for output filename. Falls back to input folder/file name. |
| `METADATA_FILENAME` | `""` | Filename of Metadata CSV in `data/maps/`. Auto-detected if only one exists. |
| `SAVE_COMBINED_INTERMEDIATE` | `True` | Save combined-but-not-normalized TSV to `data/combined/`. Disable for large Cell Painting runs. |
| `LOAD_CHUNK_SIZE` | `100` | Files loaded per batch. Lower if memory is tight; raise if loading is slow. |

### Cell 3b — Transfection gate

| Parameter | Default | Notes |
|-----------|---------|-------|
| `ENABLE_568_GATE` | `True` | Set `False` to skip and keep all cells. |
| `GATE_568_COLUMN` | `'good cell - Intensity Cell Alexa 568 Mean'` | Column to gate on. Case-insensitive. Auto-detects fallback. |
| `GATE_568_MIN` | `None` | Lower cutoff — removes non-transfected cells (too dim). |
| `GATE_568_MAX` | `None` | Upper cutoff — removes garbage: necrotic cells, clumps, debris. |

### Cell 4 — Feature cleaning

| Parameter | Default | Notes |
|-----------|---------|-------|
| `NAN_THRESHOLD` | `0.05` | Drop features where >5% of cells are missing. Pycytominer / Broad Institute standard. |
| `DROP_NAN_ROWS` | `True` | After feature cleaning, drop any cell still containing a NaN. Required for PCA and UMAP. |

### Cell 5 — Normalization

| Parameter | Default | Notes |
|-----------|---------|-------|
| `ANCHOR_KEYWORDS` | `["F12", "mock"]` | All keywords must be present in the Label for a cell to count as the normalization anchor. |
| `ANCHOR_FALLBACK` | `"mock"` | Single-keyword fallback if no label matches all `ANCHOR_KEYWORDS`. Hard error if neither matches. |
| `PLATE_COLUMN` | `None` | Set to a column name (e.g. `"Source_File"`) to normalize per-plate independently. |

### Cell 6 — Variance + Correlation filter

| Parameter | Default | Notes |
|-----------|---------|-------|
| `VARIANCE_THRESHOLD` | `1e-3` | Drop near-zero variance features on normalized data. Catches algorithmic constants. |
| `CORRELATION_THRESHOLD` | `0.95` | Drop the most-redundant feature from each correlated pair. Computed on mock cells only. 0.90–0.95 for Cell Painting; 0.99 for curated small datasets. |

### Cell 6b — Spherize

| Parameter | Default | Notes |
|-----------|---------|-------|
| `ENABLE_SPHERIZE` | `False` | Apply ZCA-cor whitening. Recommended for Cell Painting → UMAP. Do not use this CSV for violin plots — z-scores lose their "deviation from mock" interpretation. |
| `SPHERIZE_REGULARIZATION` | `1e-6` | Added to eigenvalues before inversion to prevent blow-up on near-singular matrices. |

### Cell 7 — Subsampling + Output

| Parameter | Default | Notes |
|-----------|---------|-------|
| `ENABLE_SUBSAMPLING` | `False` | Reduce exported cell count. Useful for sharing subsets. |
| `SUBSAMPLE_N` | `20000` | Target total cells. Stratified by `Unique_ID` (equal quota per well). |
| `OUTPUT_FOLDER` | `<PROJECT_ROOT>/data/preprocessed` | Destination for all output files. |

---

## Filtering order and rationale

Steps run in this fixed order. Order matters.

**0. Transfection gate** *(Cell 3b — on raw data)*
Filters cells by raw 568 fluorescence. Lower cutoff removes non-transfected cells; upper cutoff removes garbage. Must run on raw data — threshold is a raw intensity value, and the mock anchor must come from the transfected population only.

**1. Duplicate detection** *(Cell 4)*
Regex `^(.+)\.\d+$` catches SIMA duplicate columns (e.g. `Feature` vs `Feature.1`). Identical duplicates are dropped; conflicting duplicates are flagged.

**2. NaN feature threshold** *(Cell 4)*
Eliminates structurally missing features (segmentation failures, division-by-zero in ratio metrics). Missing Not At Random — imputation would inject noise. 5% threshold is the Broad Institute / Pycytominer standard.

**3. Row-level NaN drop** *(Cell 4)*
After feature cleaning, discard any cell still carrying a NaN. Required for PCA and UMAP.

**4. MAD z-score normalization** *(Cell 5)*
Mock-anchored, per-plate robust normalization. Runs before filtering because correlations on raw data reflect plate noise, not biology.

**5. Variance filter** *(Cell 6 — post-normalization)*
Drops near-constant features after normalization. Running on raw data would incorrectly discard SER texture and other small-range features. After z-scoring all features are on the same scale.

**6. Correlation filter** *(Cell 6 — mock-anchored)*
Drops one feature from each correlated pair — the one with highest total correlation sum among features involved in above-threshold pairs. Computed on mock cells only so treatment-driven correlations are not flagged as redundant. Reduces ~2600 Cell Painting features to ~500–800 orthogonal descriptors.

**7. Spherize / ZCA-cor whitening** *(Cell 6b — optional)*
Fit on mock cells, applied to all cells. Removes remaining linear correlations and equalises feature variance. Use this CSV for UMAP and clustering only — not for violin plots where MAD z-score interpretation is needed.

---

## Normalization rationale

**Why MAD z-score:** Resistant to outliers. Formula: `z = (x − median_mock) / (1.4826 × MAD_mock)`.

**Why mock-anchored:** Z-scores quantify deviation from the healthy resting state. Treatment effects do not inflate the normalization baseline.

**Why per-plate:** Plate edge effects, illumination gradients, and imaging-day drift are plate-specific. Per-plate normalization removes each plate's technical baseline for safe cross-plate comparison.

**Zero-MAD features:** Features where all mock cells are identical produce MAD = 0. Assigned scale = 1.0, passed through unchanged, flagged in output.

---

## Output files

Written to `data/preprocessed/`. Files never overwrite — if a same-day file exists, a numeric suffix is added (`_1`, `_2`, etc.).

**When `ENABLE_SPHERIZE = False` (curated datasets):**
- `{alias}_preprocessed_{date}.csv` — MAD z-score normalized, for all engines.
- `run_info_{alias}_{date}.json` + `.txt`

**When `ENABLE_SPHERIZE = True` (Cell Painting):**
- `{alias}_preprocessed_spherized_{date}.csv` — ZCA-cor whitened, for UMAP and clustering.
- `{alias}_preprocessed_{date}.csv` — MAD z-scores only, for fingerprinting, violin plots, and feature-relationship analysis. Contains exactly the same cells as the spherized CSV for row-level alignment.
- `run_info_{alias}_spherized_{date}.json` + `.txt`

---

## Two-CSV workflow for Cell Painting

With `ENABLE_SPHERIZE = True`, both CSVs are exported in a single run:

```
*_preprocessed_spherized_{date}.csv  → UMAP Engine (DATASET_MODE='painting', PCA_N_COMPONENTS=50)
*_preprocessed_{date}.csv            → Curated_Engine, UMAP fingerprinting
```

In downstream engines, set `EXCLUDE_FEATURE_PATTERNS = ['568']` to exclude the mCherry transfection marker from morphological analysis while keeping it available for expression-phenotype correlation work.

---

## What stays off in downstream engines

When data comes from this notebook, all filter stubs in downstream engines remain `False`:

```python
ENABLE_NAN_THRESHOLD       = False
ENABLE_VARIANCE_FILTER     = False
ENABLE_DUPLICATE_DETECTION = False
ENABLE_CORRELATION_FILTER  = False
```
