# Feature Plotter

Batch generation of publication-ready per-feature violin plots with Mann-Whitney U statistics. Takes single-cell
feature data from the Preprocessing Engine or from Orange Data Mining, translates machine-generated column names
into biological labels, sorts conditions into a meaningful axis order, visually crops extreme outliers for
readability, and writes a statistics sheet alongside every plot.

---

## Workflow

1. **Cell 1 — data import.** Scans the data directory for CSV files and lists them. Enter the number of the file
   to use.
2. **Cell 2 — batch plotter.** Configure the settings block at the top of the cell, then run. Generates PDFs and
   statistics sheets for the entire dataset.

---

## Cell 2 settings

### Channel translation (`CHANNEL_MAP`)

Orange exports raw instrument column names (e.g. `good cell - Intensity Cell Alexa 488 Mean`). `CHANNEL_MAP`
rewrites these into readable biological labels on plots and in exported files.

- Example: `'Alexa 488': 'Actin (488)'`
- Leave as `{}` to skip translation.

### Statistics control (`STATS_MODE`)

Controls how the Mann-Whitney U test selects its baseline (control) group.

- **`local`** — partitions the plot into sub-families by major condition (e.g. F12, Starve), finds the `mock` within
  *each* family, and draws statistical brackets only within that family.
- **`global`** — compares every group on the plot against a single universal baseline (e.g. `mock_f12`).

### Two-tier group sorting

Group names do not need to be typed exactly; the script builds the x-axis using longest-match keyword detection.

- **`CONDITION_ORDER`** — the major blocks (e.g. `['F12', 'Starve', 'bafa']`).
- **`VARIANT_ORDER`** — treatments within each block (e.g. `['mock', '3S', '3SV', '3L']`).
- **`EXCLUDE_KEYWORDS`** — any group whose name contains one of these (e.g. `['Starve']`) is dropped before both
  plotting and statistics.

### Outlier cropping (`AUTO_CROP_OUTLIERS`)

High-content single-cell data often contains extreme outliers that compress the violin bodies to invisibility.

With `AUTO_CROP_OUTLIERS = True`, the top 1% and bottom 0.5% are cropped **visually, independently per group**, so
the violin body stays legible regardless of baseline shifts. **The Mann-Whitney U test always uses 100% of the
uncropped data.**

If the crop is used in a figure, state it in the legend:

> Violin plots are visually truncated at the 99th percentile to display population density. Statistics were
> calculated using the complete, uncropped dataset.

---

## Outputs

Each run creates a timestamped folder under `plots/` (e.g. `plots/MyData_2026-03-16_1430/`) containing:

1. **`.pdf` vector plots** — editable in Illustrator, named using the biological translations.
2. **`_stats.csv` sheets** — per-feature Mann-Whitney U results: n counts, means, raw p-values, significance stars,
   and the family baseline used for each comparison.
3. **`run_info.txt`** — plain-text record written once per run, capturing the input file, all settings, the feature
   list, groups analysed, excluded groups, condition/variant order, and experiment notes. Written so the folder is
   self-documenting when revisited months later.
