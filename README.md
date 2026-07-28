# Cardiomorphology Pipeline

Single-cell morphological profiling for high-content fluorescence microscopy, developed for cardiac disease models. The methods are general — any Cell Painting-style dataset works. Raw SIMA data enters the Preprocessing Engine and exits as a clean, normalized CSV that all downstream engines read directly.

**Status:** research code, actively developed.

All paths below are relative to the repository root.

---

## Pipeline Overview

```
Raw microscope data (SIMA .txt files, one per well)
       ↓
 Preprocessing_Engine   ← gate → filter → MAD normalize → correlation filter → CSV
       ↓
 data/preprocessed/     ← preprocessed CSV + run_info JSON/TXT
       ↓
 ┌─────────────────────────────────────────────┐
 │  Feature_Plotter   per-feature violin plots │
 │  Heatmap_Engine    feature relationships    │  ← run in any order
 │  UMAP_Engine       dimensionality reduction │
 └─────────────────────────────────────────────┘
```

Most downstream engines also accept Orange ML exported CSVs directly (legacy path).

---

## Notebooks

### `/Preprocessing_Engine` — Raw data → clean CSV
Takes raw SIMA `.txt` files, applies a 568 fluorescence transfection gate, removes NaN and low-variance features, applies MAD z-score normalization anchored to mock/control cells, and runs a correlation filter to remove redundant features. Outputs a labeled, normalized CSV ready for all downstream engines.

- Plate map setup via Cells 0a/0b (Excel grid → Metadata CSV)
- 568 gate histogram for visual threshold selection
- MAD z-score normalization (mock-anchored, per-plate capable)
- Provenance receipt: JSON + plain-text `.txt` per run

### `/Feature_Plotter` — Violin plots
Publication-ready per-feature violin plots with Mann-Whitney U statistics. Outputs PDF violins + `_stats.csv` per feature + `run_info.txt`.

- Two-tier smart group sorting (condition → variant, longest-match)
- Local or global control mode for statistics
- Per-group visual outlier cropping (statistics always use full data)

### `/Heatmap_Engine` — Feature-relationship analysis (curated feature sets)
Four tools for a small, curated feature set (~50–100 interpretable features), all reading one
experiment-config cell (Cell 1). Answers *what changed* and *which features move together* — and how
those relationships rewire between conditions.

- **Signature heatmap:** conditions × features, colour = each feature's effect size vs control (*what changed*).
- **Correlation heatmap:** feature × feature within a state, clustered → *which features go together* (modules).
- **Differential correlation:** Fisher-z difference vs a matched control → how relationships *rewire* (default FHOD3-variant vs mock), with a Cohen's-q-ranked most-rewired table.
- **Pair zoom-in:** the 2-D clouds for a rewired pair, one panel per condition, with per-group trend lines.

Reads the **non-spherized** preprocessed CSV. Shared helpers live in `pipeline_common.py`
(loader, metadata columns, palette, folder/receipt helpers, Fisher-z), imported by the Heatmap Engine.

### `/UMAP_Engine` — Dimensionality reduction
UMAP embedding of the full feature space across all groups. Includes HDBSCAN clustering, feature fingerprinting, cluster composition/enrichment charts, cluster export, and parameter sweep with silhouette leaderboard. A localized-UMAP mode (Cells 9–10) recomputes UMAP/HDBSCAN/fingerprint on a chosen treatment or cluster subset to surface within-subgroup structure.

**Limitations — read before interpreting cluster statistics.** Cell morphology is a **continuum**, not a set of
discrete types, which makes two things this engine does lossy. First, hard HDBSCAN clustering assigns
"between-archetype" cells to noise rather than to a state, so they drop out of downstream tables. Second, per-cell
chi-square or Fisher tests on a cluster × group contingency table are **pseudoreplicated** — they treat thousands
of cells drawn from a handful of wells as independent samples, when the true experimental unit is the well. This
inflates significance, sometimes dramatically. Treat clustering output as **exploratory structure discovery**; for
claims about treatment effects, the correct test operates on replicates, not cells.


---

## Data

Preprocessed CSVs and run_info files live in `data/preprocessed/`. Raw SIMA experiment folders go in `data/raw/`. Plate maps go in `data/maps/`. Intermediate combined TSVs go in `data/combined/`.

The `data/` folder is not tracked — it holds experiment data and is excluded by `.gitignore`. Create it locally before the first run.

---

## Environment

All notebooks run on the `work` conda env (Python 3.12, Miniforge). To recreate it:

```
conda env create -f work_env.yml
conda activate work
```

Then select the `work` kernel in Jupyter and run any engine's notebook top to bottom.

**One setting to change after cloning.** Each notebook's first cell defines the project root it reads and writes
under — `PROJECT_ROOT` in the Preprocessing Engine, `FOLDER_PATH` in the UMAP and Heatmap Engines, and the
`sys.path` entry that locates `pipeline_common.py`. Point these at wherever the repository lives on your machine;
everything else is derived from them.

