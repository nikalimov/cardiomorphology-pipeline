"""
pipeline_common.py — shared building blocks for the Cell Painting analysis notebooks.

WHAT THIS IS
------------
For a long time each notebook (Heatmap, Feature Plotter, UMAP, ...) carried its
OWN copy-pasted copy of the same handful of functions: the CSV loader, the list of
"metadata" columns to keep out of the maths, the colour palette, the feature-name cleaner.
Every time the Preprocessing Engine added a new column, all those copies had to be edited by
hand — and whenever one got missed, features and labels silently leaked into each other.

This module is the single home for that shared code. A notebook imports what it needs from
here instead of pasting it. Fix a bug once, every notebook that imports it is fixed.

WHAT STAYS IN THE NOTEBOOK
--------------------------
Anything that describes YOUR EXPERIMENT rather than the tool stays in the notebook's config
block at the top, where you can see and edit it: CONDITION_ORDER, VARIANT_ORDER,
VARIANT_FAMILIES, and the curated feature list. This module only holds tool machinery.
Exception: stain names (which channel = which stain) live in each experiment's plate map
and are read by channel_map_for() — see section 2b.

HOW A NOTEBOOK USES IT
----------------------
Add a small bootstrap at the top of a cell:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path.cwd().parent))    # repository root, where this file lives
    import pipeline_common as pc

...then call e.g. ``pc.load_orange_csv(...)``, ``pc.build_variant_palette(...)``, etc.

Currently imported by: Curated_Engine.
"""

import os
import re
import datetime
import warnings

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors


# =====================================================================
#  1. LOADING A CSV  (works for both Preprocessing-Engine and Orange files)
# =====================================================================
# The Preprocessing Engine writes a plain CSV: one header row, then data.
# Old Orange exports put 2-3 extra "type/role" rows just under the header
# (rows full of words like 'continuous', 'meta', 'class'). The loader
# below auto-detects those extra rows and skips them, so the SAME function
# reads either format. A plain Engine CSV simply has zero rows to skip.

ORANGE_TYPE_KEYWORDS = {'string', 'continuous', 'discrete',
                        'ordered', 'time', 'date', 'datetime'}
ORANGE_ROLE_KEYWORDS = {'class', 'meta', 'ignore', 'weight', 'skip'}


def _is_orange_metadata_row(row_series):
    """True if a row looks like an Orange type/role row (>=50% of its cells
    are Orange keywords). Exact per-cell matching, not substring search."""
    cells = row_series.dropna().astype(str).str.strip().str.lower()
    if cells.empty:
        return False
    all_kw = ORANGE_TYPE_KEYWORDS | ORANGE_ROLE_KEYWORDS
    hits   = sum(1 for v in cells if v in all_kw)
    return (hits / len(cells)) >= 0.50


def load_orange_csv(path, grouping_col):
    """Load a dataset CSV, transparently handling Orange or plain-Engine format.

    Returns (df, orange_meta_cols):
      df               - the full DataFrame (all columns kept, incl. metadata)
      orange_meta_cols - set of columns the Orange role row flagged 'meta'/'ignore'
                         (empty for a plain Engine CSV). Kept in df but excluded
                         from the feature list so they never enter any calculation.
    """
    probe = pd.read_csv(path, header=None, nrows=5, dtype=str)
    skip  = [i for i in range(1, min(5, len(probe)))
             if _is_orange_metadata_row(probe.iloc[i])]

    orange_meta_cols = set()
    header_row = probe.iloc[0]
    for row_idx in skip:
        row_vals = probe.iloc[row_idx].astype(str).str.strip().str.lower()
        if any(v in ORANGE_ROLE_KEYWORDS for v in row_vals):
            for col_idx, role in enumerate(row_vals):
                if role in ORANGE_ROLE_KEYWORDS and role != 'class' and col_idx < len(header_row):
                    col_name = str(header_row.iloc[col_idx])
                    if col_name != 'nan':
                        orange_meta_cols.add(col_name)
            break

    df = pd.read_csv(path, skiprows=skip, low_memory=False)
    assert grouping_col in df.columns, (
        f"Column '{grouping_col}' not found after loading. Rows skipped: {skip}. "
        "Check your CSV / grouping column name.")
    assert not pd.to_numeric(df[grouping_col], errors='coerce').notna().all(), (
        f"'{grouping_col}' looks fully numeric — wrong rows may have been skipped.")

    if skip:
        print(f"  Orange format detected — skipped metadata rows: {skip}")
        if orange_meta_cols:
            print(f"  Orange meta columns detected: {len(orange_meta_cols)} "
                  "(kept for reference, excluded from features)")
    else:
        print("  Plain CSV (Preprocessing Engine format) — no header rows to skip")
    return df, orange_meta_cols


def warn_if_spherized(path):
    """Correlation/scatter must use the NON-spherized file. Spherizing (ZCA
    whitening) deliberately removes feature-to-feature correlation, so a
    correlation plot on spherized data would look empty by construction.
    Print a loud warning if a '_spherized' file was picked. Returns True if
    the filename looks spherized."""
    is_sph = '_spherized' in os.path.basename(path).lower()
    if is_sph:
        print("\n  " + "!" * 60)
        print("  WARNING: this file looks SPHERIZED (whitened).")
        print("  Spherizing removes feature-to-feature correlation on purpose,")
        print("  so correlations/scatter here will be misleading.")
        print("  Use the non-spherized '..._preprocessed_<date>.csv' sibling instead.")
        print("  " + "!" * 60 + "\n")
    return is_sph


# =====================================================================
#  2. SEPARATING FEATURES FROM METADATA
# =====================================================================
# METADATA columns are things that describe a cell (which well it came from,
# its X/Y position, its ID) rather than measure it. They are numeric but are
# NOT morphology features, so they must be kept out of correlations/plots.
# This is the single canonical list — add new Preprocessing-Engine columns
# HERE and every notebook that imports it is updated at once.

META_COLUMNS = [
    # grouping / provenance
    'Label', 'Source_File', 'Unique_ID', 'Rep_ID', 'Normalization_Anchor',
    # SIMA positional / acquisition columns
    'WellName', 'Row', 'Column', 'Timepoint', 'Field', 'RefId',
    'Object Number', 'X', 'Y', 'Bounding Box', 'ax', 'ay',
    # columns added by the UMAP Engine export (so UMAP CSVs don't leak these
    # as if they were real features)
    'UMAP_1', 'UMAP_2', 'HDBSCAN_Cluster', 'original_row_idx',
]

# Harmony numbers the nuclei in each image ("good cell - Object No in Nuclei",
# "... Object No in Nuclei Selected").  These are labels, not measurements, and
# their names carry a population prefix, so they are matched by text.  The
# Preprocessing Engine drops them at load since 2026-11-13; this catches older
# exports that still contain them.
OBJECT_ID_PATTERN = 'object no in'

# Backwards-compatible alias — older notebooks referred to this as _pipeline_meta.
_pipeline_meta = META_COLUMNS


def feature_columns(df, grouping_col, orange_meta_cols=(), exclude_patterns=None):
    """Return the list of raw column names that are genuine morphology features.

    Drops: the grouping column, anything starting with 'meta', Orange-flagged
    meta columns, the canonical META_COLUMNS list, and (optionally) any column
    whose name contains one of exclude_patterns (case-insensitive substring).
    Always drops object-ID columns (see OBJECT_ID_PATTERN)."""
    orange_meta_cols = set(orange_meta_cols)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feats = [c for c in numeric_cols
             if c != grouping_col
             and not c.lower().startswith('meta')
             and c not in orange_meta_cols
             and c not in META_COLUMNS
             and OBJECT_ID_PATTERN not in c.lower()]
    if exclude_patterns:
        keep = [c for c in feats
                if not any(p.lower() in c.lower() for p in exclude_patterns)]
        dropped = len(feats) - len(keep)
        if dropped:
            print(f"  Excluded {dropped} feature(s) matching {list(exclude_patterns)}")
        feats = keep
    return feats


def clean_feature_name(raw_name, channel_map):
    """Turn an ugly raw column name into a readable label.
    Strips any Orange object-class prefix ('good cell - ...') and applies the
    channel_map substitutions (e.g. 'Alexa 488' -> 'Actin (488)')."""
    name = str(raw_name).split(" - ")[-1].strip()
    for raw_ch, bio_name in channel_map.items():
        name = name.replace(raw_ch, bio_name)
    return name


# =====================================================================
#  2b. STAIN NAMES — read from the experiment's plate map, not typed per notebook
# =====================================================================
# Harmony only records "Alexa 488/568/647"; what was stained differs per experiment.
# Each plate map (data/maps/<experiment>_grid.xlsx) holds a small block under the
# well grid, on the same sheet:
#
#       Channels   | Stain
#       Alexa 488  | Actin
#       Alexa 568  | mCherry
#       Alexa 647  | CytoC
#
# Every engine looks this up from the file it loads, so the names are written
# down once per experiment.  Before 2026-11-19 each notebook had its own typed-in
# list, which silently carried one experiment's stains into the next.

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MAPS_DIR = os.path.join(PROJECT_ROOT, 'data', 'maps')
PREPROCESSED_DIR = os.path.join(PROJECT_ROOT, 'data', 'preprocessed')


def plate_map_files(maps_dir=MAPS_DIR):
    """{experiment name: path} for every filled plate map in data/maps/
    ('<name>_grid.xlsx' -> '<name>'); skips the blank template and Excel lock files."""
    out = {}
    if not os.path.isdir(maps_dir):
        return out
    for f in sorted(os.listdir(maps_dir)):
        if (not f.lower().endswith('.xlsx') or f.startswith('~$')
                or f.lower() == 'plate_template.xlsx'):
            continue
        out[re.sub(r'_grid$', '', os.path.splitext(f)[0], flags=re.I)] = os.path.join(maps_dir, f)
    return out


def experiment_name_for(input_file):
    """The experiment a preprocessed CSV belongs to: the receipt's experiment_alias
    if a run_info_*.json sits next to it, else its folder under data/preprocessed/,
    else the file name up to '_preprocessed'."""
    import glob
    import json
    folder = os.path.dirname(os.path.abspath(input_file))
    for receipt in sorted(glob.glob(os.path.join(folder, 'run_info_*.json'))):
        try:
            with open(receipt, encoding='utf-8') as f:
                alias = json.load(f).get('experiment_alias')
            if alias:
                return str(alias)
        except (OSError, ValueError):
            pass
    try:
        rel = os.path.relpath(os.path.abspath(input_file), PREPROCESSED_DIR)
        if not rel.startswith('..') and os.sep in rel:
            return rel.split(os.sep)[0]
    except ValueError:            # different drive on Windows
        pass
    return re.split(r'_preprocessed', os.path.basename(input_file), flags=re.I)[0]


def find_plate_map(input_file, maps_dir=MAPS_DIR):
    """Path of the plate map for this input file, or None.  The map whose name is
    the LONGEST start of the experiment name wins, so segmentation copies such as
    '26.10.27ET1ISORNAi488seg' or '26.9.28GalActinTom20_647' use their parent map."""
    exp = experiment_name_for(input_file).lower()
    hits = [(len(name), path) for name, path in plate_map_files(maps_dir).items()
            if exp.startswith(name.lower())]
    return max(hits)[1] if hits else None


def read_map_channels(map_path):
    """The 'Channels' block under the plate grid -> {'Alexa 488': 'Actin (488)', ...}.
    A bare number ('488') means 'Alexa 488'; the wavelength is appended to the stain
    name unless already there.  Rows with no stain are skipped.  {} if no block."""
    raw = pd.read_excel(map_path, sheet_name=0, header=None, dtype=str)
    first = raw.iloc[:, 0].fillna('').astype(str).str.strip()
    start = [i for i, v in enumerate(first) if v.lower() in ('channels', 'channel')]
    if not start:
        return {}
    out = {}
    for i in range(start[0] + 1, len(raw)):
        token = first.iloc[i]
        if not token:
            break
        stain = str(raw.iloc[i, 1]).strip() if raw.shape[1] > 1 and pd.notna(raw.iloc[i, 1]) else ''
        if not stain or stain.lower() == 'nan':
            continue
        if re.fullmatch(r'\d{3}', token):
            token = f'Alexa {token}'
        wl = re.fullmatch(r'Alexa\s*(\d{3})', token, flags=re.I)
        if wl and wl.group(1) not in stain:
            stain = f'{stain} ({wl.group(1)})'
        out[token] = stain
    return out


def channel_map_source(input_file, channel_map, maps_dir=MAPS_DIR):
    """For receipts: where a channel map came from ('from X_grid.xlsx' or 'set in notebook')."""
    map_path = find_plate_map(input_file, maps_dir)
    if map_path and read_map_channels(map_path) == dict(channel_map):
        return f'from {os.path.basename(map_path)}'
    return 'set in notebook'


def channel_map_for(input_file, override=None, maps_dir=MAPS_DIR, verbose=True):
    """Stain names for this input file's feature labels.

    override (a dict typed in a notebook) wins when non-empty.  Otherwise the
    'Channels' block of the experiment's plate map.  If neither exists, returns {}
    so plots show the plain 'Alexa 488' names — never a guessed stain."""
    if override:
        if verbose:
            print(f"  Stain names: set in this notebook (override) — {override}")
        return dict(override)
    map_path = find_plate_map(input_file, maps_dir)
    channels = read_map_channels(map_path) if map_path else {}
    if verbose:
        if channels:
            print(f"  Stain names from {os.path.basename(map_path)}: "
                  + ', '.join(f'{k} = {v}' for k, v in channels.items()))
        else:
            where = (f'{os.path.basename(map_path)} has no "Channels" block' if map_path else
                     f'no plate map in data/maps/ matches "{experiment_name_for(input_file)}"')
            print("\n  " + "!" * 66)
            print(f"  NOTE: {where}.")
            print("  Plots will show plain channel names (Alexa 488 ...). To name the stains,")
            print("  add under the well grid of the plate map, on the same sheet:")
            print("      Channels  | Stain")
            print("      Alexa 488 | <stain>      (one row per channel)")
            print("  " + "!" * 66 + "\n")
    return channels


def resolve_curated(include_names, feature_cols, name_map):
    """Map a user-picked curated list to raw feature columns.

    include_names may contain readable/cleaned names (what you see in plots) OR
    raw column names — both are accepted. Returns (curated_raw, missing) where
    curated_raw preserves the order given and drops duplicates, and missing lists
    any names that could not be matched (so the notebook can warn about typos)."""
    name_map_inv = {v: k for k, v in name_map.items()}
    feature_set  = set(feature_cols)
    curated, missing = [], []
    for nm in include_names:
        if nm in name_map_inv:
            raw = name_map_inv[nm]
        elif nm in feature_set:
            raw = nm
        else:
            missing.append(nm)
            continue
        if raw not in curated:
            curated.append(raw)
    return curated, missing


# =====================================================================
#  3. GROUP ORDERING
# =====================================================================

def resolve_sort_keys(found_groups, condition_order, variant_order):
    """For each group label, work out its condition index and variant index by
    longest-substring match against the ordered lists (999 = no match). Used to
    sort groups into a sensible, consistent order across plots."""
    group_info = {}
    for g in found_groups:
        c_hits = [(i, c) for i, c in enumerate(condition_order)
                  if c and c.lower() in g.lower()]
        c_idx  = max(c_hits, key=lambda x: len(x[1]))[0] if c_hits else 999
        v_hits = [(j, v) for j, v in enumerate(variant_order)
                  if v and v.lower() in g.lower()]
        v_idx  = max(v_hits, key=lambda x: len(x[1]))[0] if v_hits else 999
        group_info[g] = {'c_idx': c_idx, 'v_idx': v_idx}
    return group_info


# =====================================================================
#  4. COLOURS  (family-anchored: each variant family gets a base colour,
#               members are progressively lightened shades of it)
# =====================================================================

def _lighten(hex_color, factor):
    rgb = mcolors.to_rgb(hex_color)
    return mcolors.to_hex(tuple(c + (1.0 - c) * factor for c in rgb))


def _darken(hex_color, factor=0.3):
    rgb = mcolors.to_rgb(hex_color)
    return mcolors.to_hex(tuple(max(0.0, c * (1.0 - factor)) for c in rgb))


def build_variant_palette(variant_order, variant_families):
    """Assign each variant a colour: a shade of its family's base colour,
    lightened step-by-step for successive members of the same family."""
    family_members = {fam: [] for fam in variant_families}
    unmatched      = []
    for var in variant_order:
        hits = [(fam, len(fam)) for fam in variant_families
                if fam.lower() in var.lower()]
        if hits:
            best_fam = max(hits, key=lambda x: x[1])[0]
            family_members[best_fam].append(var)
        else:
            unmatched.append(var)
    palette = {}
    for fam, members in family_members.items():
        n = len(members)
        for i, var in enumerate(members):
            factor = 0.40 * (i / max(n - 1, 1))
            palette[var] = _lighten(variant_families[fam], factor)
    for var in unmatched:
        palette[var] = '#bdc3c7'
    return palette


def get_group_color(group_label, variant_palette, variant_order):
    """Pick a group's colour by its longest-matching variant substring."""
    v_hits = [(j, v) for j, v in enumerate(variant_order)
              if v and v.lower() in group_label.lower()]
    if not v_hits:
        return '#bdc3c7'
    best_var = max(v_hits, key=lambda x: len(x[1]))[1]
    return variant_palette.get(best_var, '#bdc3c7')


# =====================================================================
#  5. SMALL UTILITIES
# =====================================================================

def _base_name(name):
    """Strip a trailing channel suffix like ' (488)' so mean/median of the same
    channel share a base name."""
    return re.sub(r'\s*\(\d+\)\s*$', '', str(name)).strip()


def is_trivial_pair(f1, f2):
    """True if two feature names are the same measurement on the same channel
    (e.g. two spellings of the same thing) — a correlation between them is
    trivially ~1 and not biology."""
    return _base_name(f1) == _base_name(f2)


def safe_filename(s):
    """Make a string safe to use as a filename (letters/digits/-/_ only, capped)."""
    return re.sub(r'[^\w\-]', '_', str(s))[:40]


# =====================================================================
#  6. CORRELATION STATS HELPERS
# =====================================================================

def fisher_z(r):
    """Fisher z-transform (arctanh). Correlation coefficients are NOT on a linear
    scale, so before subtracting/averaging them you convert to z, work in z-space,
    then convert back with inv_fisher_z. Clipped to avoid infinities at r = +/-1."""
    r = np.clip(np.asarray(r, dtype=float), -0.999999, 0.999999)
    return np.arctanh(r)


def inv_fisher_z(z):
    """Inverse Fisher z-transform (tanh) — back to a correlation coefficient."""
    return np.tanh(np.asarray(z, dtype=float))


# =====================================================================
#  7. OUTPUT FOLDER TAXONOMY + RUN RECEIPT
# =====================================================================
# Every run drops its plots under:  plots/<dataset_key>/<timestamp>/
# so repeated runs on the same dataset stack tidily instead of flooding one flat
# folder, and different datasets never mix.

def dataset_key_from(input_file, alias=""):
    """Folder name for this dataset: the alias if given, else the full CSV
    filename (untrimmed, so every output folder traces back to its input)."""
    if alias:
        return alias
    return os.path.splitext(os.path.basename(input_file))[0]


def make_run_dir(engine_dir, dataset_key, kind=None, subfolders=(), ts=None, suffix=""):
    """Create the run folder and return (out_dir, timestamp).

    Layout: plots/<dataset_key>/<kind>/<timestamp>[_suffix]/  — kind is the analysis
    type (e.g. 'signature', 'correlation', 'differential', 'pair_zoom'), so repeated
    runs of the SAME analysis stack together and different analyses never interleave.
    suffix tags the run folder with the key setting used (e.g. 'loss', 'variant-vs-mock')
    so you can tell from the folder name alone which option was applied. If kind is None,
    falls back to plots/<dataset_key>/<timestamp>/. Named subfolders are created inside."""
    ts = ts or datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    leaf = f"{ts}_{suffix}" if suffix else ts
    parts = [engine_dir, "plots", dataset_key] + ([kind] if kind else []) + [leaf]
    out_dir = os.path.join(*parts)
    os.makedirs(out_dir, exist_ok=True)
    for sf in subfolders:
        os.makedirs(os.path.join(out_dir, sf), exist_ok=True)
    return out_dir, ts


def run_info_header(notebook_name, input_file, df, grouping_col, channel_map,
                    input_is_spherized=False):
    """Build the common top of a run_info.txt receipt (as a list of lines):
    notebook name, input file, date, spherized flag, channel map, per-group cell
    counts. The calling notebook appends its own engine-specific settings/provenance."""
    lines = [
        f"Notebook:    {notebook_name}",
        f"Input file:  {os.path.basename(input_file)}",
        f"Run date:    {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Input type:  {'SPHERIZED (warning!)' if input_is_spherized else 'non-spherized (correct for correlation)'}",
        "",
        "Channel map:" + (f"  ({channel_map_source(input_file, channel_map)})" if channel_map else ""),
    ]
    if channel_map:
        for raw, bio in channel_map.items():
            lines.append(f"  {raw} -> {bio}")
    else:
        lines.append("  (none — raw feature names used)")
    lines += ["", f"Groups ({len(df):,} cells total):"]
    for g, n in df.groupby(grouping_col, sort=False).size().items():
        lines.append(f"  {g}: {n:,} cells")
    return lines


def provenance_block(condition_order, variant_order, excluded_groups,
                     orange_meta_cols, notes):
    """Build the '--- Provenance ---' footer of a run_info.txt receipt."""
    return [
        "",
        "--- Provenance ---",
        "Preprocessing:   MAD z-score normalized, mock-anchored "
        "(Preprocessing Engine or Orange), NON-spherized",
        f"Condition order: {', '.join(str(c) for c in condition_order)}",
        f"Variant order:   {', '.join(str(v) for v in variant_order)}",
        f"Excluded groups: {', '.join(excluded_groups) if excluded_groups else '(none)'}",
        f"Orange spatial cols excluded: {len(orange_meta_cols)}",
        "",
        "Notes:",
        f"  {notes.strip() if notes.strip() else '(none)'}",
    ]


# =====================================================================
#  8. WELL-LEVEL STATISTICS
# =====================================================================
# Cells sitting in the same well are NOT independent samples of the biology —
# they are one well measured many times. Testing thousands of cells makes almost
# any difference "significant". Everything below first reduces each well to ONE
# number, then compares wells (n = 3 or 6 in these experiments).
#
# Welch's t-test rather than a rank test: rank tests have a hard floor of
# p = 0.10 at 3-vs-3, so they can never produce a star no matter how large the
# effect. Welch has no such floor, and each well summary already pools hundreds
# to thousands of cells.

WELL_SUMMARY_METHODS = {
    'median': 'median of the cells in the well — "did the typical cell shift?"',
    'mean': 'mean of the cells in the well',
    'spread': 'interquartile range — "did the population get more variable?"',
    'fraction_responding': 'fraction of cells past a z threshold — '
                           '"what proportion of cells responded?"',
    'distribution_distance': 'how far the whole distribution sits from the control '
                             '(earth-movers distance) — captures shift, spread and shape',
}


def well_summary(df, feature, grouping_col, well_col, method='median',
                 responder_z=2.0, reference_values=None):
    """Reduce each well to one number. Returns a tidy [group, well, value] frame.

    The statistics only require ONE value per well — nothing says it has to be a
    median. A median cannot see a responding subpopulation: if a perturbation
    drives 30% of cells into a new state the median barely moves. The other
    methods here answer different questions from the same cells.

    'distribution_distance' needs reference_values (the pooled control cells);
    the other methods ignore it."""
    if method not in WELL_SUMMARY_METHODS:
        raise ValueError(f"unknown summary {method!r}; "
                         f"choose from {sorted(WELL_SUMMARY_METHODS)}")
    grouped = df.dropna(subset=[feature]).groupby([grouping_col, well_col])[feature]

    if method == 'median':
        out = grouped.median()
    elif method == 'mean':
        out = grouped.mean()
    elif method == 'spread':
        out = grouped.apply(lambda s: s.quantile(0.75) - s.quantile(0.25))
    elif method == 'fraction_responding':
        out = grouped.apply(lambda s: float((s.abs() > responder_z).mean()))
    else:  # distribution_distance
        from scipy.stats import wasserstein_distance
        if reference_values is None or len(reference_values) == 0:
            raise ValueError("distribution_distance needs reference_values")
        ref = np.asarray(reference_values, dtype=float)
        out = grouped.apply(lambda s: float(wasserstein_distance(s.values, ref)))

    return out.reset_index().rename(columns={feature: 'value'})


def build_comparisons(plot_order, group_info, condition_order, variant_order,
                      stats_mode='local', local_control_variant='mock',
                      global_control_keyword=''):
    """Work out which groups get compared to which control.

    'local'  — each variant against the control variant of ITS OWN condition.
    'global' — everything against one single control group.

    Returns a list of (family, control_group, test_group)."""
    comparisons = []
    if stats_mode == 'local':
        for i_cond, cond in enumerate(condition_order):
            cond_groups = [g for g in plot_order if group_info[g]['c_idx'] == i_cond]
            if not cond_groups:
                continue
            if local_control_variant in variant_order:
                ctrl_idx = variant_order.index(local_control_variant)
                controls = [g for g in cond_groups if group_info[g]['v_idx'] == ctrl_idx]
            else:
                controls = [g for g in cond_groups
                            if local_control_variant.lower() in g.lower()]
            if not controls:
                continue
            ctrl = controls[0]
            comparisons += [(cond, ctrl, g) for g in cond_groups if g != ctrl]
    elif stats_mode == 'global':
        matches = [g for g in plot_order if global_control_keyword.lower() in g.lower()]
        if matches:
            ctrl = matches[0]
            comparisons += [('Global', ctrl, g) for g in plot_order if g != ctrl]
    return comparisons


def compare_to_controls(df, feature, grouping_col, well_col, comparisons,
                        summary='median', responder_z=2.0):
    """Welch t-test on per-well summaries for each comparison.

    Returns one record per comparison. p-val is NaN (with a Note) when a group
    has fewer than 2 wells, rather than raising."""
    from scipy.stats import ttest_ind

    sub = df.dropna(subset=[feature])
    records = []

    for family, control, test in comparisons:
        rec = {
            'Feature': feature, 'Family': family, 'Control': control, 'Group': test,
            'Summary': summary,
            'n_wells_control': 0, 'n_wells_group': 0,
            'n_cells_group': int((sub[grouping_col] == test).sum()),
            'Effect': np.nan, 'p-val': np.nan, 'Note': '',
        }

        pair = sub[sub[grouping_col].isin([control, test])]
        if summary == 'distribution_distance':
            # Each well is scored against the pooled control cells. Control wells
            # use leave-one-out pooling, otherwise they would score near zero by
            # construction and the comparison would be rigged.
            ctrl_cells = sub.loc[sub[grouping_col] == control, feature].values
            rows = []
            for grp, wl in pair.groupby([grouping_col, well_col]).groups.keys():
                cells = pair.loc[(pair[grouping_col] == grp) & (pair[well_col] == wl),
                                 feature].values
                if grp == control:
                    ref = sub.loc[(sub[grouping_col] == control)
                                  & (sub[well_col] != wl), feature].values
                else:
                    ref = ctrl_cells
                if len(cells) == 0 or len(ref) == 0:
                    continue
                from scipy.stats import wasserstein_distance
                rows.append({grouping_col: grp, well_col: wl,
                             'value': float(wasserstein_distance(cells, ref))})
            wells = pd.DataFrame(rows)
        else:
            wells = well_summary(pair, feature, grouping_col, well_col,
                                 method=summary, responder_z=responder_z)

        if wells.empty:
            rec['Note'] = 'no wells'
            records.append(rec)
            continue

        c_vals = wells.loc[wells[grouping_col] == control, 'value'].dropna().values
        t_vals = wells.loc[wells[grouping_col] == test, 'value'].dropna().values
        rec['n_wells_control'] = len(c_vals)
        rec['n_wells_group'] = len(t_vals)

        if len(c_vals) < 2 or len(t_vals) < 2:
            rec['Note'] = (f'need >=2 wells per group '
                           f'(got {len(c_vals)} vs {len(t_vals)})')
            records.append(rec)
            continue

        rec['Effect'] = float(np.median(t_vals) - np.median(c_vals))
        with warnings.catch_warnings():
            # scipy warns about precision loss when two groups of wells are
            # nearly identical. That is a real situation (it just means no
            # difference) and the resulting p-value is ~1, so the warning is
            # noise in a notebook rather than something to act on.
            warnings.simplefilter('ignore', RuntimeWarning)
            rec['p-val'] = float(ttest_ind(c_vals, t_vals, equal_var=False)[1])
        records.append(rec)

    return records


def benjamini_hochberg(pvals):
    """Corrected p-values (q). NaN entries pass through untouched.

    Applied WITHIN a feature rather than across a whole run: a curated feature
    list is hand-picked and often contains near-duplicate exports, so pooling it
    would make one feature's q depend on how many OTHER features happened to be
    extracted — an extraction setting leaking into the statistics. Correcting
    across hundreds of tests also flattens every star to a single '*', because
    the step-up rule pulls the smallest q up to the level set by the bulk."""
    p = np.asarray(pvals, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return q
    vals = p[ok]
    n = len(vals)
    order = np.argsort(vals)
    ranked = vals[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    q[ok] = out
    return q


SIG_STARS = ('*', '**', '***', '****')


def stars_for(q, cutoff=0.05):
    """Star label for a corrected p-value.

    At n=3 the tier mostly reflects replicate count, not effect strength: the
    two groups must be ~7 well-to-well SDs apart to reach '***' and ~12.7 for
    '****'. Read the star as pass/fail and the effect size for magnitude."""
    if q is None or (isinstance(q, float) and np.isnan(q)):
        return 'n/a'
    if q >= cutoff:
        return 'ns'
    return '****' if q < 0.0001 else '***' if q < 0.001 else '**' if q < 0.01 else '*'


def two_way_anova(well_table, factor_a, factor_b, value_col='value'):
    """Balanced two-way ANOVA: two main effects plus their interaction.

    Answers a different question from the pairwise brackets. A bracket asks
    "is this construct different from mock within this one condition"; the main
    effect asks "does construct matter across ALL conditions". A non-significant
    interaction is what licenses collapsing across the other factor.

    Because it describes the whole panel, annotate it as text above the figure
    or one span across all groups — never as a bracket between two violins,
    which would misrepresent a main effect as a pairwise comparison.

    Returns a dict of term -> {F, p, df, df_resid}, or {'error': ...} when the
    design is not a complete balanced grid."""
    from scipy.stats import f as f_dist

    tab = well_table.dropna(subset=[value_col])
    a_levels = sorted(tab[factor_a].unique())
    b_levels = sorted(tab[factor_b].unique())
    a, b = len(a_levels), len(b_levels)
    if a < 2 or b < 2:
        return {'error': f'need >=2 levels of each factor (got {a} and {b})'}

    counts = tab.groupby([factor_a, factor_b]).size()
    if len(counts) != a * b:
        return {'error': 'design is not a complete grid — some factor '
                         'combinations have no wells'}
    if counts.nunique() != 1:
        sizes = sorted(int(x) for x in counts.unique())
        msg = (f'unbalanced design - {factor_a} x {factor_b} combinations hold '
               f'{" / ".join(str(s) for s in sizes)} wells; this routine assumes '
               'the same number in each')
        # A cell holding an exact multiple of the others usually means two
        # groups were read as the same level, i.e. a name is missing from the
        # level list rather than the experiment being genuinely unbalanced.
        if len(sizes) == 2 and sizes[1] % sizes[0] == 0:
            merged = sorted({str(k[0]) for k, v in counts.items() if v == sizes[1]})
            msg += (f'. {sizes[1]} is a multiple of {sizes[0]}, which usually means '
                    f'two groups are being read as one level - check '
                    f'{", ".join(merged)}')
        return {'error': msg}
    n = int(counts.iloc[0])
    if n < 2:
        return {'error': 'need >=2 wells per factor combination to estimate error'}

    grand = tab[value_col].mean()
    mean_a = tab.groupby(factor_a)[value_col].mean()
    mean_b = tab.groupby(factor_b)[value_col].mean()
    mean_ab = tab.groupby([factor_a, factor_b])[value_col].mean()

    ss_a = b * n * sum((mean_a[l] - grand) ** 2 for l in a_levels)
    ss_b = a * n * sum((mean_b[l] - grand) ** 2 for l in b_levels)
    ss_ab = n * sum((mean_ab[(i, j)] - mean_a[i] - mean_b[j] + grand) ** 2
                    for i in a_levels for j in b_levels)
    ss_total = ((tab[value_col] - grand) ** 2).sum()
    ss_resid = ss_total - ss_a - ss_b - ss_ab

    df_a, df_b = a - 1, b - 1
    df_ab = df_a * df_b
    df_resid = a * b * (n - 1)
    if df_resid <= 0 or ss_resid <= 0:
        return {'error': 'no residual variance left to test against'}
    ms_resid = ss_resid / df_resid

    out = {}
    for name, ss, dfree in ((factor_a, ss_a, df_a),
                            (factor_b, ss_b, df_b),
                            (f'{factor_a} x {factor_b}', ss_ab, df_ab)):
        fval = (ss / dfree) / ms_resid
        out[name] = {'F': float(fval), 'p': float(f_dist.sf(fval, dfree, df_resid)),
                     'df': dfree, 'df_resid': df_resid}
    out['n_wells_per_cell'] = n
    return out


# =====================================================================
#  9. FEATURE-PAIR RELATIONSHIPS  (single-cell information)
# =====================================================================
# These are the one thing in this pipeline that genuinely needs single cells:
# a correlation BETWEEN two features is computed across cells within a state,
# and cannot be recovered from per-well averages at all. Aggregating to wells
# would destroy exactly the quantity being measured.
#
# Correlations are differenced in Fisher-z space, never as raw r: r is not on a
# linear scale, so r=0.8 -> 0.9 is a far bigger change than r=0.1 -> 0.2. The
# resulting delta-z is Cohen's q, read as 0.1 small / 0.3 medium / 0.5 large.

def correlation_within(df, features, method='spearman', min_cells=100):
    """Feature-by-feature correlation across the cells of one state."""
    sub = df[features].apply(pd.to_numeric, errors='coerce')
    if len(sub) < min_cells:
        return None
    return sub.corr(method=method)


def differential_correlation(df, features, grouping_col, control, treated,
                             method='spearman', min_cells=100,
                             drop_trivial=True):
    """How feature-pair relationships REWIRE between two states.

    Returns a frame of pairs with the correlation in each state and their
    Fisher-z difference (Cohen's q), strongest first. None if either state has
    too few cells."""
    a = correlation_within(df[df[grouping_col] == control], features,
                           method, min_cells)
    b = correlation_within(df[df[grouping_col] == treated], features,
                           method, min_cells)
    if a is None or b is None:
        return None

    dz = fisher_z(b.values) - fisher_z(a.values)
    rows = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            f1, f2 = features[i], features[j]
            if drop_trivial and is_trivial_pair(f1, f2):
                continue
            if not np.isfinite(dz[i, j]):
                continue
            rows.append({
                'feature_1': f1, 'feature_2': f2,
                'r_control': a.values[i, j], 'r_treated': b.values[i, j],
                'delta_z': dz[i, j], 'abs_delta_z': abs(dz[i, j]),
            })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out['effect'] = pd.cut(out['abs_delta_z'], [-0.01, 0.1, 0.3, 0.5, np.inf],
                           labels=['negligible', 'small', 'medium', 'large'])
    # arctanh explodes towards |r| = 1, so r 0.99 -> 0.97 yields delta z = -0.55
    # while the relationship is, biologically, unchanged. Flag those rather
    # than let them head the ranking.
    out['unstable'] = (out[['r_control', 'r_treated']].abs().min(axis=1) > 0.95)
    # A relationship that reverses sign is a stronger statement than one that
    # merely weakens, so it is worth calling out separately.
    out['pattern'] = np.where(
        np.sign(out['r_control']) != np.sign(out['r_treated']), 'reverses',
        np.where(out['r_treated'].abs() < out['r_control'].abs(),
                 'weakens', 'strengthens'))
    return out.sort_values('abs_delta_z', ascending=False).reset_index(drop=True)


def build_contrast_pairs(groups, group_info, condition_order, variant_order,
                         axis='condition', control_value=''):
    """Which (control, treated) states to compare for a rewiring analysis.

    axis='condition' holds the construct fixed and varies the treatment
    (drug vs vehicle). axis='construct' holds the treatment fixed and varies
    the construct (variant vs mock). The two ask different questions and on
    real data they do not give the same answer."""
    pairs = []
    if axis == 'condition':
        ctrl_idx = next((i for i, c in enumerate(condition_order)
                         if str(c).lower() == str(control_value).lower()), None)
        if ctrl_idx is None:
            return pairs
        for v_idx in sorted({group_info[g]['v_idx'] for g in groups}):
            same_variant = [g for g in groups if group_info[g]['v_idx'] == v_idx]
            ctrl = [g for g in same_variant if group_info[g]['c_idx'] == ctrl_idx]
            if not ctrl:
                continue
            for g in same_variant:
                if g != ctrl[0]:
                    pairs.append((variant_of(g, variant_order), ctrl[0], g))
    else:
        ctrl_idx = next((j for j, v in enumerate(variant_order)
                         if str(v).lower() == str(control_value).lower()), None)
        if ctrl_idx is None:
            return pairs
        for c_idx in sorted({group_info[g]['c_idx'] for g in groups}):
            same_cond = [g for g in groups if group_info[g]['c_idx'] == c_idx]
            ctrl = [g for g in same_cond if group_info[g]['v_idx'] == ctrl_idx]
            if not ctrl:
                continue
            for g in same_cond:
                if g != ctrl[0]:
                    pairs.append((condition_of(g, condition_order), ctrl[0], g))
    return pairs


def _hit_fractions(sub, axis_col, sig_col='Sig'):
    """Per level of axis_col, (number significant, number tested)."""
    return {key: (int(rows[sig_col].isin(SIG_STARS).sum()), int(len(rows)))
            for key, rows in sub.groupby(axis_col)}


def describe_feature(sub, variant_col='Variant', family_col='Family',
                     effect_col='Effect', sig_col='Sig'):
    """Plain-English summary of how one feature behaves across the design.

    Deliberately CHARACTERISES rather than filters: an effect shared by every
    construct is a finding about the gene, not noise to discard. Returns
    (pattern, constructs, conditions, direction)."""
    if sub.empty:
        return 'no data', '-', '-', '-'

    sig = sub[sub[sig_col].isin(SIG_STARS)]
    by_variant = _hit_fractions(sub, variant_col, sig_col)
    by_family = _hit_fractions(sub, family_col, sig_col)
    constructs = ', '.join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(by_variant.items()))
    conditions = ', '.join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(by_family.items()))

    if sig.empty:
        return 'background (nothing significant)', constructs, conditions, '-'

    signs = set(np.sign(sig[effect_col].dropna()))
    direction = 'up' if signs == {1.0} else 'down' if signs == {-1.0} else 'mixed'

    if len(sig) == len(sub):
        label = ('core effect — every construct, every condition'
                 if direction != 'mixed' else 'every comparison, mixed direction')
        return label, constructs, conditions, direction

    def split(frac_map):
        strong = [k for k, (s, n) in frac_map.items() if n and s / n >= 2 / 3]
        absent = [k for k, (s, n) in frac_map.items() if n and s / n <= 1 / 3]
        return strong, absent

    v_strong, v_absent = split(by_variant)
    f_strong, f_absent = split(by_family)

    def phrase(kind, strong, absent):
        # Naming the exceptions reads better than listing the majority.
        if len(absent) < len(strong):
            return f"all {kind}s except {', '.join(sorted(absent))}"
        return f"{kind}-selective — {', '.join(sorted(strong))}"

    if v_strong and v_absent:
        return phrase('construct', v_strong, v_absent), constructs, conditions, direction
    if f_strong and f_absent:
        label = phrase('condition', f_strong, f_absent).replace(
            'condition-selective', 'condition-dependent')
        return label, constructs, conditions, direction
    return f'partial ({len(sig)} of {len(sub)})', constructs, conditions, direction


def duplicate_groups(features):
    """Flag features whose names differ only by a trailing '(2)'.

    SIMA exports sometimes contain the same measurement twice. Those look like
    independent results in a ranked table when they are not."""
    base_of = {f: re.sub(r'\s*\(\d+\)\s*$', '', str(f)).strip() for f in features}
    counts = {}
    for base in base_of.values():
        counts[base] = counts.get(base, 0) + 1
    return {f: ('duplicate set' if counts[b] > 1 else '') for f, b in base_of.items()}


def variant_of(group_label, variant_order):
    """The longest variant name matching this group label."""
    hits = [v for v in variant_order if v and v.lower() in group_label.lower()]
    return max(hits, key=len) if hits else group_label


def condition_of(group_label, condition_order):
    """The longest condition name matching this group label."""
    hits = [c for c in condition_order if c and c.lower() in group_label.lower()]
    return max(hits, key=len) if hits else group_label
