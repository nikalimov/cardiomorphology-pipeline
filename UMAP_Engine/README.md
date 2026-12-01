# UMAP Engine

Dimensionality reduction and cluster visualisation for preprocessed imaging data.

## Requirements

Install into your `work` conda environment:

```
pip install umap-learn hdbscan plotly pandas numpy scipy scikit-learn ipywidgets
```

## Input

Two CSV formats are supported:

**Preprocessing Engine output** (`data/preprocessed/*_preprocessed_*.csv`) — the recommended path. Data is already MAD z-score normalised (anchored to the mock/control well, per plate), gated, and filtered. All SIMA/Harmony metadata columns are automatically excluded from the feature matrix. Use the `_spherized` CSV for Cell Painting scale — the engine auto-detects the non-spherized sibling and uses **spherized values for clustering, non-spherized values for the fingerprint** (see Fingerprint report below).

**Orange ML exported CSV** — the legacy path. The loader automatically detects and skips Orange metadata rows (type/role headers).

## Workflow

Run cells in order. Sub-lettered cells (`2b`, `5b`, `8b`, `9b`) are optional diagnostics/selectors that run alongside the main step. Most cells can be re-run independently once their dependencies have run once.

| Cell | Purpose | Re-runnable? |
|------|---------|--------------|
| 1 | File picker — select CSV from `data/preprocessed/` | Run first always |
| 2 | Config + data preparation + PCA (painting mode) + shared helpers | Re-run to change parameters |
| **2b** | **N_NEIGHBORS selector** — sweep + pick the clustering neighbourhood *before* Cell 3 | Optional; run before 3 |
| 3 | UMAP + interactive scatter HTML + lasso widget + run folder | Re-run to try different parameters |
| 4 | Reverse lookup — recover original CSV rows from lasso selection | Requires lasso in Cell 3 widget |
| 5 | HDBSCAN clustering + convex-hull plot + **writes `run_info.txt`** | Re-run to change `MIN_CLUSTER_SIZE` |
| **5b** | **Per-well / replicate support** — cluster reproducibility + outlier-well QC | Optional; after Cell 5 |
| 6 | Cluster composition + enrichment + the **fingerprint report** (one page: map, marker heatmap, cluster cards, compare-two-clusters, per-well QC) | Re-run after Cell 5 (and 5b) |
| **6b** | **Histogram files** — one SVG per feature for the clusters you list (`FP_HIST_CLUSTERS`), each vs all other cells, plus a combined overlay folder; `FP_HIST_FEATURES` = top N / `'significant'` / `'all'`. Reuses Cell 6's statistics | Optional; after Cell 6. Empty list = skipped |
| 7 | Cluster export — per-cluster + combined CSVs (into `cluster_csvs/`) | Optional; after Cell 5 |
| 8 | Localized UMAP — pick a treatment / HDBSCAN cluster subset to drill into | After Cell 5; re-run to pick a different subset |
| **8b** | **Local N_NEIGHBORS selector** — sweep + pick for the subset | Optional; after 8, before 9 |
| 9 | Recompute UMAP + HDBSCAN + fingerprint + composition + enrichment on that subset; **writes `run_info_local.txt`** | After Cell 8; re-run to retune |
| **9b** | **Per-well / replicate support (local)** — reproducibility QC for the subset | Optional; after Cell 9 |

> There is no Cell 10, and the old silhouette-based `N_NEIGHBORS × MIN_DIST` sweep (former Cell 8) was **removed** — it scored the wrong thing (silhouette on the 2D viz coordinates by group label) *after* the pipeline had already run. Its useful half (a cluster-coloured 2D grid over `N_NEIGHBORS`) now lives in the outcome-blind selectors (2b / 8b), which run *before* clustering.

## N_NEIGHBORS selectors (Cells 2b / 8b)

`N_NEIGHBORS` is the one UMAP parameter that actually shapes the clustering (under the `highdim_umap` default it feeds the clustering UMAP; `MIN_DIST` is viz-only there). Rather than guess, the selector rebuilds the **real clustering path** for each candidate value and reports a comparison table + a cluster-coloured 2D grid, so you pick before committing. Cell 2b is for the full run; Cell 8b is the same for a local subset.

Config: `SWEEP_N_NEIGHBORS` (values to try) and `RUN_SWEEP` (`True` computes + caches in the kernel; set `False` to re-render/re-pick without recomputing). The picker sets `N_NEIGHBORS` at runtime (default 30 full / ≤20 local).

**Score key:**

| Column | Meaning |
|--------|---------|
| `nn` | N_NEIGHBORS value tested |
| `n_clusters` | HDBSCAN clusters found (unassigned cells excluded) |
| `unassigned` | % of cells in no cluster (label −1; HDBSCAN calls these "noise") |
| `n_robust` | clusters with HDBSCAN persistence ≥ `PERSIST_MIN` (0.05; stable modes — **higher is better**). Receipts made before 2026-09-29 used 0.10 and say so. |
| `max_p` | highest single-cluster persistence |
| `n_conc` | clusters driven by too few wells (pseudoreplication flag; informational on small subsets) |
| `med_eff` | median effective # of wells contributing to a cluster |

**Selection is deliberately outcome-blind.** Pick `N_NEIGHBORS` on **persistence + well support + cluster structure only** — never on which value makes the enrichment/treatment story look best. The grid is coloured by **HDBSCAN cluster, not by treatment**, for exactly this reason. Look at enrichment (Cell 6) *once*, after the value is locked. This is the difference between validation and p-hacking.

**Caveats:**
- **Per-dataset.** Don't hard-code a value — re-run the selector for each dataset (bigger N generally wants higher `nn`).
- **Local subsets want *lower* `nn`** (fewer, more homogeneous cells), and the well-support columns use relaxed thresholds because `eff_wells` caps at the small number of wells in the subset.
- **A missing gradation is a result.** If one `nn` behaves nothing like its neighbours (e.g. a lone value collapsing to 2 clusters with ~0% unassigned while 10 and 20 give ~16), that's an **instability**, not a discovery — UMAP's graph→layout and HDBSCAN's density cut are both threshold operations, so the response to `nn` is piecewise, not smooth. On data with strong discrete structure the sweep looks smooth (real clusters pin the layout); a jumpy sweep is itself evidence the data is a **continuum**. Near-zero unassigned is a trap (the embedding smeared structure together), not a virtue.

## Per-well / replicate support (Cells 5b / 9b)

Fine clustering (many small clusters) risks **pseudoreplication** — a cluster's apparent drug enrichment could be driven by cells from a single well. These diagnostic cells check reproducibility *without changing the clustering or any statistic*. Cell 5b is for the full run; 9b is the local twin.

- **Cluster × well heatmap** with an A/B/C toggle: **A** = cluster composition (row-normalised → a row lit by one column = one-well-driven cluster); **B** = well composition incl. unassigned cells (column-normalised → a column unlike its condition neighbours = outlier well); **C** = B with unassigned cells dropped + renormalised (display lens only).
- **Flag table** per cluster: `eff_wells` = 1 / Σ(well share²) (effective # of contributing wells), `max_well_share`, replicates of the top condition, and a `CONCENTRATED` flag (`eff_wells < 3` **or** `max_well_share > 0.5`; relaxed to `< 2` / `> 0.6` for small local subsets).

A cluster worth chasing should be **multi-well, multi-replicate** — a `CONCENTRATED` cluster is a pseudoreplication risk to treat with caution. This doubles as QC for wells that were pooled without per-well inspection.

## Key parameters

### UMAP (Cell 2)

| Parameter | Default | Notes |
|-----------|---------|-------|
| `N_NEIGHBORS` | 30 | Set via Cell 2b. 5–15 micro-clusters; 30–50 general profiling; 100+ global structure only. |
| `MIN_DIST` | 0.1 | Viz-only under the `highdim_umap` clustering default. 0.0–0.05 tight; 0.1 baseline; 0.2–0.5 continuous spread. |
| `METRIC` | `cosine` | Keep cosine for MAD-normalised Cell Painting data. |
| `COLOUR_BY` | `Label` | Any column in df. |
| `DATASET_MODE` | `'curated'` | `'painting'` applies PCA before UMAP; `'curated'` feeds features directly. |
| `PCA_N_COMPONENTS` | `50` | Painting mode only. Integer = fixed; float 0–1 = variance fraction. 50 is the Pycytominer standard for spherized data. |
| `EXCLUDE_KEYWORDS` | `[]` | Drop groups whose label contains any of these strings. |
| `EXCLUDE_FEATURE_PATTERNS` | `[]` | Drop features by column-name substring, e.g. `['568']`. |
| `CHANNEL_MAP_OVERRIDE` | `{}` | Leave empty: stain names are read from the **Channels \| Stain** block under the well grid of the experiment's plate map (`data/maps/<experiment>_grid.xlsx`), written once per experiment. Fill this in only to relabel a single run, e.g. `{'Alexa 488': 'CellRox (488)'}` (keys as in the CSV); it then wins over the plate map. Cell 2 prints which stains it used, or warns that it found none and falls back to plain channel names. The result (`CHANNEL_MAP`) drives label display *and* the fingerprint's channel axis. |

### HDBSCAN (Cell 5)

**Clustering space** — Cell 5 prompts at runtime for *which space* HDBSCAN clusters in (Enter = default). Separate from the 2D UMAP, which is always what's plotted:

| Choice | Clusters on | When to use |
|--------|-------------|-------------|
| `[1] highdim_umap` (default) | a fresh high-dim UMAP (`CLUSTER_UMAP_N_COMPONENTS`=10, `min_dist=0`) | **Recommended.** Coherent clusters + avoids 2D distortion; resolves more distinct subtypes. |
| `[2] pca` | top `CLUSTER_PCA_N_COMPONENTS` PCs (painting) / features (curated) | Rigorous in theory, but **on spherized data usually leaves every cell unassigned** (whitened cloud has no density peaks). Kept for curated/non-spherized inputs. |
| `[3] 2d_umap` | the 2D UMAP coordinates | Cleanest-*looking*, but clusters UMAP distortions and the low unassigned fraction is partly manufactured. Legacy. |

Each space carries its own params in `CLUSTER_PARAMS` (edit a row to tune that mode). Higher-D spaces need a low `min_samples`. **Cell 9's local run prompts the same way and defaults to the global choice** (blank = same), so runs stay comparable.

| Parameter | Default | Notes |
|-----------|---------|-------|
| `CLUSTER_PARAMS[mode]['min_cluster_size']` | 50 | Smallest group considered a cluster. Kept fine deliberately — coarsening collapses the continuum into one blob and destroys the drug-enrichment resolution that is the signal. |
| `CLUSTER_PARAMS[mode]['min_samples']` | `None` (2d) / `15` (pca) / `6` (highdim) | Membership conservativeness. Higher-D spaces need a low value or nearly every cell ends up unassigned. |
| `CLUSTER_PCA_N_COMPONENTS` | 15 | `pca` mode only. |
| `CLUSTER_UMAP_N_COMPONENTS` | 10 | `highdim_umap` only. |
| `CLUSTER_UMAP_MIN_DIST` | 0.0 | `highdim_umap` only — 0.0 = sharpest density. |
| `SHOW_CLUSTER_HULLS` | `False` | Convex-hull boundaries; off because projected outliers distort them. |

### Fingerprint report (Cell 6, mirrored in Cell 9)

The fingerprint answers *"what do the cells in each cluster look like, and how sure can I be?"* Cell 6 writes **one page**, `fingerprints/fingerprint_report.html`, that reads top to bottom as a talk would:

1. **The map** — the UMAP coloured by group (Cell 3) and by cluster (Cell 5).
2. **Where the cells went** — composition and enrichment bars.
3. **What separates the clusters** — an overview heatmap with the same number of rows per cluster, so a big cluster can't crowd out a small one. Opens on the more stable clusters; a checkbox shows all of them. Click a column to jump to that cluster's card.
4. **Cluster by cluster** — one card per cluster: a plain-English summary, the features that set it apart, the real value distributions (a two-humped curve means the cluster holds two cell states), which part of the cell and which stain the differences sit in, and where the cluster sits on the map. The header has a quick trust badge: **seen across many wells**, or **⚠ mostly from one or two wells**.
5. **Compare two clusters** — pick any two to see what separates them from *each other*. Two clusters of the same treatment get near-identical one-vs-rest marker lists; this tells them apart. It compares what cells look like, not how many there are (that's a differential-abundance question).
6. **Quality check** — the per-well support from Cell 5b (included only if 5b ran after the latest Cell 5).

The page ends with an auto-written methods section, worded from that run's own numbers.

**Feature names** can be shown in **plain English** ("Phalloidin (488) dark-gap clumpiness – inner ring"), **technical** form (the Harmony name), or both. A switch at the top changes every plot; hovering always shows both. A search box filters to matching features. The names are parsed from the Harmony/Columbus feature grammar (`[Intensity] <Compartment> Region <Channel> <Measurement> [SER-<Texture>]`), using the plate map's stain names for the channel.

**What the numbers mean:**
- **Effect size = AUROC.** Pick one cell from the cluster and one from anywhere else: AUROC is the chance the cluster cell has the higher value (0.5 = no difference). It's built from ranks, so a lopsided or two-humped distribution doesn't distort it the way an average would. Values come from the **non-spherized** features (spherized is for clustering only).
- **Significance is well-level, never cell-level.** Within each well, the median of the cluster cells is compared with the median of the other cells, then a paired t-test across wells and Benjamini–Hochberg correction. **The well is the replicate.** Results come in **three states**: significant (●), not significant, and **not testable** (⚠, too few cells per well). A small cluster spread thinly across wells is under-powered, not empty.
- **Negative control** runs every time: cluster labels are shuffled within wells and the test re-run, which should find ~0 significant markers. This shows the statistics aren't broken.
- **Ranking ignores cluster size on purpose.** Clusters are ordered by stability, how lopsided their treatment make-up is, and how many wells they span, so a small, treatment-specific cluster ranks above a large, undifferentiated one.

> **Read ● with care (double dipping).** The clusters were drawn from these same features, so cells inside a cluster always differ from cells outside it to some degree. A ● means *the difference is consistent from well to well*, **not** that the cluster is a real, separate population. The evidence for that comes from things the clustering never saw: **treatment enrichment**, **being seen across many wells**, **stability**, and **turning up again at other `N_NEIGHBORS` values**. Since cell shape mostly varies gradually, read most clusters as a region along a gradient: trust which way the cells differ and which treatments push cells there, not the exact boundary or cell count.

| Parameter | Default | Notes |
|-----------|---------|-------|
| `FP_TOP_K_HEATMAP` / `FP_TOP_K_CARD` | 3 / 8 | Features per cluster in the overview heatmap / on each card. |
| `FP_N_DISTRIBUTIONS` | 4 | Value-distribution strips per card. |
| `FP_MIN_CELLS_PER_WELL` / `FP_MIN_WELLS` | 5 / 3 | A well counts only with this many cells on each side; a cluster needs this many such wells to be testable. |
| `FP_ALPHA` | 0.05 | q-value cutoff for ●. |
| `FP_MAX_R` | 0.8 | Features correlated above this are treated as duplicates when filling top-K lists (otherwise one texture measure can fill a card four times at four thresholds). |
| `FP_ROBUST_ONLY` / `FP_PERSISTENCE_CUT` | `True` / 0.05 | The overview heatmap opens on clusters with at least this stability. Display only; cards are built for every cluster. |
| `FP_N_EXPAND` | 4 | Cards open by default, best-ranked first. |
| `FP_CONTROL_SHUFFLES` | 1 | Negative-control reruns. 0 to skip. |
| `FP_PAIR_TOP_N` | `'all'` | Clusters in the compare-two panel. A number limits it to the top N by ranking (use if a run with many clusters gets slow). 0 to skip. |
| `FP_STATIC_N_CLUSTERS` / `FP_STATIC_NAME_MODE` | 6 / `'plain'` | Writes `figures_for_slides.html`: same numbers, bigger type, no interactivity, one figure per printed page (print to PDF for poster-size vector figures). 0 to skip. |
| `COMPOSITION_SHOW_UNASSIGNED` | `False` | Show an "Unassigned" bar in the **composition** chart. Enrichment always keeps unassigned cells (dropping them breaks compositional closure). |

Cell 9 mirrors all of these with a `_LOCAL` suffix. The code lives in `fingerprint_common.py` at the repo root (shared with other engines). Its `group_marker_stats` function fingerprints *any* set of cells, not just an HDBSCAN cluster.


### Colour scheme (Cell 2)

| Parameter | Notes |
|-----------|-------|
| `CONDITION_FAMILIES` | `{condition: {variant_root: hex}}`. Condition sets the hue family; variant root picks the hue; V/LS suffixes lighten automatically. |
| `CONDITION_ORDER` | Order conditions are matched (longest match wins). |
| `VARIANT_ORDER` | Order variants matched; also controls lightness offset (earlier = darker root, later = lighter suffix). |

## Run receipts

Every clustering run writes a plain-text receipt so results are reproducible:

- **`run_info.txt`** (written by **Cell 5**, so you get it without running the export) — input file, UMAP + HDBSCAN parameters, **which clustering space was chosen**, the **full N_NEIGHBORS sweep table** (with the chosen value marked), cluster summary, feature count, channel map, group breakdown, quality/QC (robust-mode count, max persistence, per-well concentrated/eff-wells), and output folder.
- **`run_info_local.txt`** (written by **Cell 9**) — the same for a local subset, including whether `N_NEIGHBORS_LOCAL` was picked via Cell 8b, the 8b sweep table, and the relaxed-threshold well QC.

## Focused single-condition run (subpopulation discovery)

To find within-treatment subpopulations by restricting up front:

1. Set `EXCLUDE_KEYWORDS = ['Starve']` in Cell 2 to restrict to F12 groups
2. Use Cell 2b to pick a lower `N_NEIGHBORS` (15–20)
3. Lower `MIN_DIST` to 0.0–0.05
4. Lower `min_cluster_size` to 20–30 in Cell 5
5. Re-run Cells 2 → (2b) → 3 → 5 → 6

## Localized UMAP (Cells 8–9)

The alternative to the keyword run above: run the full pipeline once, then drill into a subpopulation *after* seeing the full result — no need to guess `EXCLUDE_KEYWORDS` up front.

1. Run Cells 1–5 on the full population.
2. **Cell 8** lists the treatments and HDBSCAN clusters actually present and prompts you to pick a subset (treatment, cluster, or both). Treatments are auto-derived from the label structure, never hand-typed. It prints size-based parameter suggestions.
3. *(Optional)* **Cell 8b** sweeps `N_NEIGHBORS_LOCAL` for the subset and stamps your pick (honoured by Cell 9).
4. **Cell 9** refits PCA, UMAP, HDBSCAN, and the fingerprint from scratch on just that subset — subtle within-subgroup structure that full-population variance flattens can now spread out. It produces the same composition + enrichment charts as Cell 6, scoped locally (group axis auto-selected: variant for a single-treatment subset, full label for multi-treatment; override with `LOCAL_COMPOSITION_GROUP_BY`).
5. *(Optional)* **Cell 9b** runs the per-well reproducibility QC on the local clusters.

Cells 8–9 use their own variables (`df_local`, `embedding_local`, `HDBSCAN_Cluster_local`, …) and never touch full-population state, so re-running Cells 5–7 afterward is unaffected. Local parameters default to Cell 8's suggestions and auto-clamp if too large for the subset. Note the local fingerprint compares each local cluster with the **rest of the subset**, not the full dataset, so the same feature can rank differently in a local and a full report. Local subsets have fewer cells per well, so expect more "not testable" clusters.

## Cell Painting workflow

1. Load `*_preprocessed_spherized_{date}.csv` in Cell 1
2. Set `DATASET_MODE = 'painting'`, `PCA_N_COMPONENTS = 50`, `EXCLUDE_FEATURE_PATTERNS = ['568']`, and check the stain names Cell 2 prints (they come from the plate map's **Channels | Stain** block)
3. Run Cell 2 → (Cell 2b to pick `N_NEIGHBORS`) → Cell 3 (UMAP on PCA components)
4. Run Cell 5 — HDBSCAN (lasso selection is impractical at this scale) → optionally Cell 5b for well QC
5. Run Cell 6 — fingerprints use the original (non-spherized) features, not PCA components

## Output

Outputs are organised per dataset:

```
plots/<dataset_key>/
├── full/<timestamp>/
│   ├── umap.html                    interactive scatter (Cell 3)
│   ├── umap_hdbscan.html            HDBSCAN clusters (Cell 5)
│   ├── umap_well_support.html       per-well/replicate QC (Cell 5b)
│   ├── umap_composition.html        % of each group per cluster (Cell 6)
│   ├── umap_enrichment.html         % of each group's cells per cluster (Cell 6)
│   ├── run_info.txt                 run receipt (Cell 5)
│   ├── fingerprints/                (Cell 6)
│   │   ├── fingerprint_report.html  the one-page report — start here
│   │   ├── figures_for_slides.html  static version for talks + posters
│   │   ├── cluster_markers.csv      every feature × cluster: both names, AUROC, q, status
│   │   ├── cluster_summary.csv      one row per cluster: size, wells, stability, enrichment
│   │   └── feature_glossary.csv     what each feature measures, in plain English
│   └── cluster_csvs/                (Cell 7)
│       ├── clusters_all_<ts>.csv
│       └── cluster_<N>_<ts>.csv
├── local/<timestamp>_<subset>/      (Cells 8–9, mirrors full: umap_local, hdbscan_local,
│                                     well_support_local, composition/enrichment_local,
│                                     run_info_local.txt, fingerprints/)
└── tuning/<timestamp>_*/            N_NEIGHBORS sweep grids + tables (Cells 2b / 8b)
```

`tuning/` holds parameter-selection artifacts; `full/` and `local/` hold run results and their QC.

## Reading the unassigned fraction (why it's often high — and usually OK)

A high unassigned fraction (HDBSCAN label `-1`, which HDBSCAN itself calls "noise") on morphology data is expected, not a failure. HDBSCAN assumes cells fall into **discrete islands** separated by sparse gaps. Cell morphology is usually a **continuum** — cell-cycle progression, dose–response gradients, partial/asynchronous responses, and stress or apoptosis trajectories all produce smooth spreads, not clean clumps. Picture a landscape with a few **hills** (the common "archetype" phenotypes) and a lot of connecting **slope**: HDBSCAN turns the hilltops into clusters and labels the slope — cells mid-transition, intermediate doses, rare states — as unassigned. On a rolling landscape most of the surface *is* slope, so 50–70% unassigned is a faithful description, not a broken run.

Consequences for interpretation:
- Clusters are the **archetype phenotypes**, not the whole population. When you report "cluster 3 is 80% DrugA," also report what fraction of cells clustered at all.
- The unassigned cells are the **continuum between archetypes** — often where graded drug effects live. A treatment that pushes cells *into* the continuum (e.g. toxicity) shows up as a **growing unassigned segment in the enrichment chart** (which is why enrichment always keeps them).
- `2d_umap`'s low unassigned fraction is partly **manufactured** — UMAP compresses the slope into the nearest hill. `highdim_umap`/`pca` show the landscape more faithfully, so unassigned cells reappear; that's honest, not worse.
- Assumes upstream QC removed segmentation artifacts/debris (the Preprocessing Engine does this). Without QC, some unassigned cells are genuine junk rather than biology.

Mental model: **HDBSCAN asks "which hilltop is this cell on (or is it on a slope)?"** The complementary question — **"is this patch of terrain getting more crowded under treatment?"** — clustering cannot answer. That needs a neighborhood method that works across the slopes rather than only on the hilltops, and that tests at the level of replicate wells rather than individual cells. When the data is a continuum, that framing is the more defensible one.


## Notes

- HDBSCAN's clustering space is selectable at runtime (Cell 5 prompt): a high-dim UMAP (**default**), the PCA components, or the 2D UMAP. Clustering directly on the 2D embedding clusters UMAP's density distortions rather than true feature-space density (cf. Chari & Pachter); `highdim_umap`/`pca` avoid that. The 2D scatter is always what's plotted regardless of clustering space.
- Unassigned cells (cluster label `-1`) are plotted in grey. The **composition** chart drops the unassigned bar by default; the **enrichment** chart always retains them as a destination category (removing it would inflate the remaining proportions — a compositional-data error).
- The fingerprint always uses the original biological features regardless of dataset mode — in painting mode, PCA is only used for UMAP/clustering, not for fingerprinting.
- Parameter selection (Cells 2b/8b) and cluster reproducibility QC (Cells 5b/9b) are the guardrails against p-hacking: pick `N_NEIGHBORS` blind, confirm clusters are multi-well/multi-replicate, and remember that a significant marker is not evidence the cluster itself is real (see the double-dipping note under the fingerprint report).
- For Cell Painting scale (72k+ cells), the inline UMAP widget may not render in VSCode — open the saved HTML directly in a browser.
- **Future direction:** a "cellGO"-style interpretive layer (map features to biological-process categories, GO-style) and other borrowings from the scRNA-seq toolbox (data-driven feature modules, module scoring, reference-signature cluster annotation, PAGA/pseudotime for the continuum) are noted as separate future work.
