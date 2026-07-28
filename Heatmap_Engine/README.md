# Heatmap Engine

Curated **feature-relationship** tools for high-content imaging: on a small, hand-picked feature
set (~50–100 interpretable features, not the full Cell Painting panel), answer *what changed after
treatment* and *which features move together* — and how those relationships **rewire** between
conditions.

**Companion notebook:** `Feature_Plotter/interactive_plots_v2.ipynb` (violin plots) — the
per-feature drill-down. This engine is the multivariate view that sits on top of it.

Shared plumbing (CSV loader, metadata columns, palette, folder/receipt helpers, Fisher-z) lives in
`pipeline_common.py` at the repository root; the cells import it.

---

## What problem does this solve?

Standard analysis asks "does this feature go up or down?" (violin plots). That misses a layer of
biology: **do features that normally co-vary become decoupled — or newly coupled — in your
condition?**

Example: mitochondrial mass and oxidative stress tend to correlate in healthy cells. If Fhod3 OE
breaks that relationship, the *mean* of each channel might look identical to mock while the
*correlation between them* has completely changed. This engine makes that visible.

---

## The four tools (run top to bottom)

| Cell | Question it answers | Readout |
|---|---|---|
| **Signature heatmap** | *What changed?* | conditions × features grid; colour = each feature's median shift vs control (= effect size, because the data is MAD-z to control). Clusters features into modules and conditions into look-alikes. |
| **Correlation heatmap** | *Which features go together?* | feature × feature correlation within a state, clustered → co-varying **modules** show as diagonal blocks. |
| **Differential correlation** | *Which relationships rewired?* | `Fisher-z(corr_test) − Fisher-z(corr_control)` per comparison. red = coupling gained, blue = coupling lost. Plus a ranked **most-rewired** table. |
| **Pair zoom-in** | *What does a rewired pair actually look like?* | the real 2-D clouds for a pair, one panel per condition, coloured by variant — see the tilt/split. |

---

## Input

Pick the **non-spherized** `data/preprocessed/*_preprocessed_<date>.csv` file. Spherizing
(ZCA whitening) removes feature-to-feature correlation on purpose, so these tools would show nothing
— Cell 1 warns you if you pick a spherized file. Old Orange ranked CSVs still load too (the type/role
header rows are detected and skipped automatically).

---

## How to use

1. **Cell 1 — Experiment Setup + File Picker.** Edit your experiment settings *once* here, pick the
   CSV, run it. Every analysis cell reads these settings automatically — you don't re-enter them.
2. Run any of **Signature / Correlation / Differential / Pair zoom-in**. (Pair zoom-in reads the
   differential's output, so run Differential first.)

For a **new dataset**: edit Cell 1, re-run it, run your analyses. That's the only place experiment
config lives.

### Cell 1 settings

| Setting | What it is |
|---|---|
| `FOLDER_PATH` | folder scanned for CSVs (default `data\preprocessed`) |
| `CHANNEL_MAP` | rename raw stains to what they label here (e.g. `Alexa 488` → `CellRox (488)` or `Actin (488)`) |
| `CONDITION_ORDER` | drugs / media, in plot order (e.g. `['F12','DMSO','666','SMIF','LatA']` or `['F12','Starve','Bafa1']`) |
| `VARIANT_ORDER` | overexpression variants (`['mock','3S','3SV','3L','3LV','3LS']`) |
| `EXCLUDE_KEYWORDS` | drop any group whose label contains these |
| `VARIANT_FAMILIES` | base colour per variant family (used by the pair zoom-in) |
| `DIFF_CONTROL_AXIS` / `DIFF_CONTROL_VALUE` | the differential contrast: `'variant'`+`'mock'` = FHOD3-OE effect (**default**); `'condition'`+`'DMSO'` (or `'F12'` for starvation sets) = drug/challenge effect |

Groups are matched by **substring (longest wins)**, so label order doesn't matter —
`Mock_DMSO` and `DMSO_mock` both parse correctly.

---

## Statistics (high-content convention, Caicedo/Carpenter 2017)

- **Effect size + reproducibility, not per-cell p-values.** Cells are not independent replicates, so
  thousands of them make any per-cell test "significant." We foreground the size of the change and
  whether it reproduces across backgrounds. The signature colour *is* the effect size (robust-SD vs
  control); the differential ranks by **|Δ Fisher-z| = Cohen's q** (0.1 small / 0.3 medium / 0.5
  large), reported as an `effect_size` band in the table.
- **Fisher-z before differencing correlations** — correlation coefficients aren't on a linear scale,
  so the differential transforms to z, subtracts, and works in z-space.
- **Confound caveat:** raw cell-to-cell correlation is inflated by cell size / intensity (bigger
  cells have more of everything), so a correlation map often looks broadly positive. Read the
  *modules* (blocks), not the overall redness — and note the *differential* largely cancels this
  shared confound, which is why rewiring is the more robust readout.
- **Deferred:** a real significance test for a rewiring aggregates to **well level** (needs the
  #wells/#plates per condition). Until then, reproducibility across backgrounds is the informal check.

---

## Pair zoom-in selection

By default it **auto-plots every pair whose |Δ Fisher-z| ≥ `MIN_ABS_DZ`** (default 0.3, Cohen's
medium) from the differential run, up to a `MAX_PAIRS` safety cap (prints a notice if exceeded — the
full list is always in `most_rewired__ALL.csv`). Narrow with `FILTER_TREATMENT`, or set
`PAIRS_TO_PLOT` to draw specific pairs instead. Set `DIRECTION = 'loss'` to plot only
**decorrelations** (lines that go flat/negative) or `'gain'` for newly-coupled pairs; the default
`'both'` shows the biggest changes either way. The run folder is tagged with the choice
(`pair_zoom/<timestamp>_loss/`) so you can tell the setting from the folder name.

Each panel shows the points plus a **per-group straight (OLS) trend line** — the line's slope across
conditions is the readable signal (positive → flat/negative = a decoupling). A 2-D density outline is
available (`DENSITY_CONTOURS = True`) but **off by default** because it's slow.

Workflow: scan the differential heatmap, spot a blue (decoupled) or red (newly coupled) cell, and
open the matching `zoom__<A>__vs__<B>.pdf`.

---

## Output structure

Everything groups by **dataset → analysis → timestamp**, so repeated runs of the same analysis stack
together and different analyses never interleave:

```
plots/
└── <dataset_key>/
    ├── signature/<timestamp>/     signature__*.pdf, signature_matrix.csv, run_info.txt
    ├── correlation/<timestamp>/   spearman/…  matrices/…  run_info.txt
    ├── differential/<timestamp>/  diff_corr__*.pdf, most_rewired__ALL.csv (+ per-comparison), run_info.txt
    └── pair_zoom/<timestamp>/     zoom__<A>__vs__<B>.pdf, run_info.txt
```

Every run writes a `run_info.txt` receipt (inputs, settings, group counts, caveats). "Generate all
variants, then delete what you don't want" is the intended workflow.

---

## Dependencies

`pandas, numpy, seaborn, matplotlib, scipy` — run on the `work` conda env.
