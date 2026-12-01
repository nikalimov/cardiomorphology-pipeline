# Cardiomorphology Pipeline

Single-cell morphological profiling for high-content fluorescence microscopy, developed for cardiac disease models. Images are acquired on an Operetta high-content imager, then segmented and measured in Signals Image Artist (SImA). The methods are general — they work on any image-based profiling dataset, from a small set of curated, interpretable features to full Cell Painting feature sets. Raw SIMA data enters the Preprocessing Engine and exits as a clean, normalized CSV that all downstream engines read directly.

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
 │  Curated_Engine    rank → violins → ANOVA   │  ← run in any order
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

### `/Curated_Engine` — Hypothesis-driven analysis (curated feature sets)
Rank-first analysis of a small, curated feature set. Every statistic treats the **well** as the replicate.
One ranked table describes every feature's pattern (core effect, construct-selective, condition-dependent,
background); the plots zoom into it.

- **Ranked table:** well-level Welch tests vs control, BH within each feature, several well summaries (median, fraction responding, spread).
- **Overview heatmap:** comparisons × features effect sizes (clipped, symlog and full-scale versions).
- **Violins:** per-feature, with per-well dots and a stats legend.
- **Two-way ANOVA:** construct × condition with interaction, on per-well values.
- **Rewiring + pair zoom:** Fisher-z differential correlation between conditions, and the 2-D clouds behind it.

Reads the **non-spherized** preprocessed CSV. Shared statistics live in `pipeline_common.py`.

### `/UMAP_Engine` — Dimensionality reduction
UMAP embedding of the full feature space across all groups. Includes HDBSCAN clustering, a one-page cluster fingerprint report (well-level statistics, plain-English feature names, per-well QC), cluster composition/enrichment charts, optional per-cluster histogram export as editable SVGs, cluster export, and an outcome-blind `N_NEIGHBORS` selector that runs before clustering. A localized-UMAP mode (Cells 8–9) recomputes UMAP/HDBSCAN/fingerprint on a chosen treatment or cluster subset to surface within-subgroup structure.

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
under — `PROJECT_ROOT` in the Preprocessing Engine, `FOLDER_PATH` in the UMAP Engine, and the
`sys.path` entry that locates `pipeline_common.py`. Point these at wherever the repository lives on your machine;
everything else is derived from them.

