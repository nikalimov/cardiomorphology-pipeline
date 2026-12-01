# Curated Engine

Hypothesis-driven analysis of a **curated** feature set: the interpretable measurements you picked out of SIMA, preprocessed **without spherizing** so every feature still means what its name says.

Every statistic treats the **well** as the replicate. Each well is reduced to one number (e.g. the median of its cells), and wells are compared with Welch's t-test. Benjamini-Hochberg correction is applied within each feature.

---

## Running it

1. **Cell 1: pick the dataset.** Lists the CSVs in `DATA_FOLDER` (default `data/preprocessed/`).
2. **Cell 2: describe the experiment.** This is the only cell you normally edit. See the checklist below.
3. **Cell 3: rank every feature.** Read the ranked table before anything else.
4. **Cells 4-6** (any order): overview heatmap, violins, two-way ANOVA.
5. **Cells 7-8** (7 before 8): rewiring, then pair zoom.

Cells 3-6 ask whether a feature's **level** moved. Cells 7-8 ask whether two features still **track each other**.

---

## Cell 2 checklist for a new dataset

| Setting | What to check |
|---|---|
| Stain names | Nothing to type here. They are read from the **Channels \| Stain** block of the experiment's plate map (see [Stain names](#stain-names) below). Check the line Cell 2 prints: it lists the stains it found, or warns that it found none. |
| `CHANNEL_MAP_OVERRIDE` | Leave empty (`{}`). Fill it in only to relabel a single run, e.g. `{'Alexa 488': 'Actin (488)'}`; it then wins over the plate map. |
| `EXTRA_CHANNEL_PATTERNS` | Features that belong to a channel without naming it (e.g. all `spot` features are 647). |
| `CONDITION_ORDER` | Every treatment, **vehicle first**. Rewiring uses the first entry as its control. |
| `VARIANT_ORDER` | **Every construct in the data.** A missing name (e.g. `Fhod3LV`) silently merges into a shorter one (`Fhod3L`). Cell 3 warns if this happens. |
| `EXCLUDE_GROUPS` | Groups to drop, matched anywhere in the label (e.g. `['H9C2', 'Fhod3LS']`, or `['Starve']` to drop a whole condition). |
| `WELL_COLUMN` | Column identifying the well. `Unique_ID` by default; older files may need `WellName`. |

### Stain names

What each channel stained changes from experiment to experiment, so it is written once, in the plate map, rather than in each notebook. Under the well grid of `data/maps/<experiment>_grid.xlsx`, on the same sheet, add:

| Channels | Stain |
|---|---|
| Alexa 488 | Phalloidin |
| Alexa 647 | TOMM20 |

One row per channel, using the channel names exactly as they appear in the feature names. Every engine reads the same block, so plots from all of them use the same stain names.

If no block is found, plots show the plain channel names (`Alexa 488` …) and Cell 2 prints a note saying so. It never guesses a stain.

---

## Older Orange-exported files

These work. Change `DATA_FOLDER` in Cell 1 to the repository's `data/` folder, where the legacy files live. Then:

- **Ranked files are already filtered.** Orange kept only its top-ranked features, so the Cell 3 channel and compartment summaries describe that subset. Each feature's own test is unaffected. Use the unranked export for the full picture.
- Legacy files usually have **6 wells per group** rather than 3. That's fine: more wells means more power.

---

## Outputs

Everything goes to `plots/<csv name>/<analysis>/<date_time>/`, so each folder traces back to its input file. Every run also writes a `run_info.txt` with the input file and settings.

| Folder | What's in it | How to use it |
|---|---|---|
| `ranking/` | `ranked_features.html` (open in a browser), `.csv`, `all_comparisons.csv`, `run_info.txt` | **Start here.** One row per feature that changed, strongest first, with a plain-English pattern (core effect, construct-selective, condition-dependent...). `all_comparisons.csv` has every individual test. |
| `overview/` | Heatmap in three colour scales (`clipped`, `symlog`, `full`) + numbers CSV | The whole experiment on one page. Three scales because a few huge effects wash out a single linear scale; pick whichever reads best. |
| `violin/` | One PDF per feature, numbered by its rank in the table | Violins of all cells, black dots = the per-well values actually tested, and a stats box with effect, q, stars and n (cells / wells) per group. |
| `anova/` | `two_way_anova.csv` | Construct × condition. `collapsible = yes`: the construct effect is the same under every condition. `NO`: report it per condition. Needs every construct under every condition. |
| `rewiring/` | Heatmap + `rewiring_all_pairs.csv` | Feature pairs whose correlation across cells changed (drug vs vehicle, or construct vs mock). |
| `pair_zoom/` | One PDF per top rewired pair | The cell clouds behind a rewiring result: check that the shift is real and not a few outliers. |

### Cell 5 switches

| Setting | Effect |
|---|---|
| `PLOT_FEATURES` | `'significant'` (default) = every feature in the ranked table. `'top'` + `PLOT_TOP_N`, `'all'`, or a list of feature names. |
| `SHOW_WELL_DOTS` | Per-well dots on/off. |
| `SHOW_STATS_LEGEND` | Stats box on/off. |
| `SHOW_N_COUNTS` | Cell and well counts in the stats box on/off. |
| `DRAW_BRACKETS` | Significance brackets on/off. |

### Cell 6 option: each construct vs control, across all conditions

Set `PAIRWISE_ANOVA = True` to also answer "does Fhod3S change this feature overall, across every treatment?" For each construct it runs the two-way ANOVA on just control + that construct, so only that sub-grid has to be complete. It works even when the full ANOVA can't.

- `PAIRWISE_FEATURES`: `'same'` (whatever `ANOVA_FEATURES` picked) or a list of feature names.
- `PAIRWISE_PLOTS`: violins with one labelled span per construct ("Fhod3S vs mock, all conditions: p = …"). The ticks mark which violins went into that test.
- `PAIRWISE_STARS`: also put each violin's within-condition result vs control above it, from the same tests as the Cell 5 brackets ("ns" in grey). Expect a construct to be "ns" in some single conditions yet significant overall: that means a consistent shift that needs the pooled wells to detect.
- Output: `anova/…/construct_vs_control_anova.csv` and `anova/…/construct_vs_control_violins/`.
- These p-values are not corrected across features or constructs. Pick the features you care about in advance rather than scanning everything.

---

## Reading the rewiring heatmap

**The violins ask whether a measurement changed. Rewiring asks whether two measurements still go together.**

In a mock population some features rise and fall together, cell by cell: cells with more actin tend to be bigger, for example. That's how the cell is built, not a treatment effect. Rewiring checks whether a drug or construct changed that rule:

- **The rule breaks:** the two features stop tracking each other. Something now controls one of them independently of the other.
- **The rule appears:** two unrelated features start tracking each other. Something new now drives both.
- **The rule flips:** they go from moving together to moving in opposite directions.

None of these says whether either feature went up or down. That's what the violins are for. Rewiring can show a construct changing *how the cell is organized* even when the average of each feature barely moves.

**On the heatmap:** each row is one comparison (e.g. `LatA_Fhod3S vs DMSO_Fhod3S`, or construct vs mock in single-condition datasets). Each column is one feature pair: the 25 that changed most; all pairs are in `rewiring_all_pairs.csv`. White means the rule didn't change, and strong color means it changed a lot (0.1 small, 0.3 medium, 0.5 large).

- **A column colored in every row** means the rule changes regardless of drug or construct, so it's a general response.
- **A square colored in only one row** means the change belongs to that drug or construct. Those are the interesting ones.
- **Compare rows for the same drug across constructs.** If mock is strongly colored and Fhod3S is pale, Fhod3S blunts that rewiring.

**Three things to check before believing a square:**

1. **Color is not "stronger" or "weaker".** Orange means the correlation moved up, purple means down. r going from +0.8 to +0.3 (a weaker positive relationship) and r going from −0.3 to −0.7 (a stronger negative one) are both purple. Read `r_control`, `r_treated` and `pattern` (reverses / weakens / strengthens) in the CSV.
2. **Check both features' violins** to see which way each one moved.
3. **It's a lead, not a result.** Correlations are computed across cells, not wells, so there's no p-value. Open the pair_zoom plot to confirm the whole cloud shifted, then confirm with level-based tests.

## Reading results: things that will catch you out

- **A correlation change gives no direction.** Rewiring tells you a relationship formed, broke or flipped. It never tells you which way either feature moved. Always check the levels in the violins before interpreting it.
- **Prefer Mean over Sum.** Sum-type intensities scale with area or object count. If area changes, Sum moves even when nothing per-unit did.
- **Spot features share one detector.** Spot count, area, intensity and spacing all come from the same thresholded spot detection, so they can all move together from one detection shift. Several spot features agreeing is one observation, not several independent ones.
- **Very large effects** (flagged in the ranked table) are often real, e.g. LatA texture features. They dominate shared colour scales, which is why the overview comes in three versions. A very tight mock spread can also inflate them, so check the violin.
- **Two-way ANOVA refuses incomplete or unbalanced designs** and prints the wells grid showing why. A doubled cell usually means a construct is missing from `VARIANT_ORDER`. An empty cell means that combination wasn't imaged. Exclude those groups to run it.
- **Do not use spherized files.** Spherizing removes feature-to-feature correlation (rewiring refuses to run) and scrambles what features mean. Spherized data is for the UMAP Engine.
