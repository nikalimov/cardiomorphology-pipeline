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
block at the top, where you can see and edit it: CONDITION_ORDER, VARIANT_ORDER, CHANNEL_MAP,
VARIANT_FAMILIES, and the curated feature list. This module only holds tool machinery.

HOW A NOTEBOOK USES IT
----------------------
Add a small bootstrap at the top of a cell:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path.cwd().parent))    # repository root, where this file lives
    import pipeline_common as pc

...then call e.g. ``pc.load_orange_csv(...)``, ``pc.build_variant_palette(...)``, etc.

Currently imported by: Heatmap_Engine.
"""

import os
import re
import datetime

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

# Backwards-compatible alias — older notebooks referred to this as _pipeline_meta.
_pipeline_meta = META_COLUMNS


def feature_columns(df, grouping_col, orange_meta_cols=(), exclude_patterns=None):
    """Return the list of raw column names that are genuine morphology features.

    Drops: the grouping column, anything starting with 'meta', Orange-flagged
    meta columns, the canonical META_COLUMNS list, and (optionally) any column
    whose name contains one of exclude_patterns (case-insensitive substring)."""
    orange_meta_cols = set(orange_meta_cols)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feats = [c for c in numeric_cols
             if c != grouping_col
             and not c.lower().startswith('meta')
             and c not in orange_meta_cols
             and c not in META_COLUMNS]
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
    """Folder-safe short name for this dataset: the alias if given, else a
    trimmed version of the CSV filename."""
    if alias:
        return alias
    return os.path.splitext(os.path.basename(input_file))[0][:25].rstrip('_').rstrip('-')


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
        "Channel map:",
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
