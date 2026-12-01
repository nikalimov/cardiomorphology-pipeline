"""Cluster fingerprinting for the UMAP Engine.

Answers "what does this cluster actually look like?" with numbers a biologist can
read and defend:

  * plain-English feature names, with the exact technical name always kept alongside
  * one-vs-rest effect sizes (AUROC) that stay honest for small and large clusters
  * significance tested at the WELL level, so cells in a well are not treated as
    independent replicates
  * a three-state result -- significant / not significant / not testable -- so an
    under-powered small cluster never reads as an empty one
  * a single interactive HTML report: overview marker heatmap + per-cluster cards

Used by Cell 6 (full population) and Cell 9 (local subset) of umap_engine.ipynb.
Kept separate from pipeline_common.py, which stays focused on loading, colours,
grouping and the shared well-level statistics.
"""
import html as _html
import json as _json
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ALPHA = 0.05
UP_C, DN_C = '#c0392b', '#2471a3'



# =====================================================================
#  1. PLAIN-ENGLISH FEATURE NAMES + MARKER STATISTICS
# =====================================================================

# =====================================================================
#  PLAIN-ENGLISH FEATURE NAMES
# =====================================================================
# The raw Harmony/Columbus grammar is:
#   "good cell - [Intensity ]<Compartment> Region <Channel> <Measurement>[ SER-<Texture>]"
# Every piece below is translated so a biologist reads structure, not jargon.

# Where the measurement was taken.
_COMPARTMENTS = {
    'Nucleus':   ('nucleus',    'the nucleus'),
    'Cytoplasm': ('cytoplasm',  'the cytoplasm (the cell minus its nucleus)'),
    'Ring':      ('inner ring', 'a ring just inside the cell edge'),
    'Membrane':  ('cell border', 'a narrow band along the cell border'),
    'Cell':      ('whole cell', 'the whole cell'),
}

# What kind of structure the SER texture filter picked out before measuring.
# SER = "Spot Enhancing Ratio" — a family of filters that isolate one shape of
# local structure so the measurement below describes THAT structure, not raw signal.
_TEXTURES = {
    'Spot':   ('speckle',     'punctate speckles (granules, puncta, aggregates)'),
    'Ridge':  ('fibre',       'fibre-like ridges (bundles, striations)'),
    'Edge':   ('edge',        'sharp intensity boundaries'),
    'Dark':   ('dark-gap',    'dark gaps and voids surrounded by signal'),
    'Hole':   ('hole',        'enclosed dark holes'),
    'Valley': ('groove',      'dark grooves running between bright structures'),
    'Saddle': ('junction',    'points where structures cross or branch'),
    'Bright': ('bright-core', 'locally bright cores'),
}

# What property of that structure was measured.
# (short label, plain explanation, higher-means)
_MEASURES = [
    (re.compile(r'Threshold Compactness (\d+)%'),
     lambda m: (f'clumpiness (brightest {m.group(1)}%)',
                f'how tightly the brightest {m.group(1)}% of pixels group together',
                'more clumped into a few dense patches; lower = spread out evenly')),
    (re.compile(r'Symmetry (\d+)'),
     lambda m: (f'symmetry (order {int(m.group(1))})',
                f'how evenly it is arranged around the cell centre '
                f'(rotational symmetry order {int(m.group(1))})',
                'more radially symmetric; lower = lopsided / polarised')),
    (re.compile(r'Radial Mean Ratio'),
     lambda m: ('centre-vs-edge balance',
                'how much signal sits centrally versus out towards the edge',
                'concentrated centrally; lower = pushed to the periphery')),
    (re.compile(r'Radial Relative Deviation'),
     lambda m: ('centre-to-edge unevenness',
                'how much the signal varies as you move from centre to edge',
                'more uneven between centre and edge; lower = flat profile')),
    (re.compile(r'Profile (\d)/(\d)'),
     lambda m: (f'band {m.group(1)} of {m.group(2)} (centre→edge)',
                f'signal in concentric band {m.group(1)} of {m.group(2)}, '
                f'counting from the centre outwards',
                'more signal in that band')),
    (re.compile(r'Haralick Correlation'),
     lambda m: ('texture regularity',
                'how predictable each pixel is from its neighbour',
                'smoother, more regular texture; lower = disordered')),
    (re.compile(r'Haralick Contrast'),
     lambda m: ('texture coarseness',
                'how sharply intensity changes between neighbouring pixels',
                'coarser, grainier texture; lower = smooth')),
    (re.compile(r'Haralick Homogeneity'),
     lambda m: ('texture uniformity',
                'how uniform the local texture is',
                'more uniform; lower = patchy')),
    (re.compile(r'Haralick Sum Variance'),
     lambda m: ('texture spread',
                'how widely local intensity varies across the region',
                'wider intensity spread — coarser texture')),
    (re.compile(r'Gabor (Min|Max)'),
     lambda m: (f'striation strength ({m.group(1).lower()})',
                'strength of regular repeating stripe-like patterns '
                '(the kind sarcomeres produce)',
                'stronger periodic striations')),
    (re.compile(r'Axial Length Ratio'),
     lambda m: ('elongation',
                'how stretched the region is along its long axis',
                'more elongated; lower = rounder')),
    (re.compile(r'SER (\w+) (\d+) px'),
     lambda m: (f'{_TEXTURES.get(m.group(1), (m.group(1).lower(), ""))[0]} amount',
                f'how much {_TEXTURES.get(m.group(1), ("", m.group(1)))[1]} signal is present',
                'more of that structure')),
    (re.compile(r'\b(Mean|Median)\b'),
     lambda m: ('average brightness', 'mean signal level', 'brighter')),
    (re.compile(r'\bMaximum\b'),
     lambda m: ('peak brightness', 'the brightest pixels', 'brighter peaks')),
    (re.compile(r'\bMinimum\b'),
     lambda m: ('darkest level', 'the dimmest pixels', 'a brighter floor')),
    (re.compile(r'\bContrast\b'),
     lambda m: ('brightness contrast', 'the spread between bright and dim pixels',
                'higher contrast')),
    (re.compile(r'\bSum per Pixel\b'),
     lambda m: ('total signal', 'total signal per pixel', 'more total signal')),
]

_CHANNEL_RE = re.compile(r'(HOECHST 33342|Alexa \d+|DAPI|Hoechst)')


def describe_feature_plain(raw_name, channel_map=None):
    """Translate one raw feature column into plain English.

    Returns a dict with:
      short     — one-line label for a plot axis, e.g.
                  "Phalloidin (488) fibre clumpiness — inner ring"
      explain   — full sentence a biologist can read cold
      higher    — what a HIGHER value of this feature means
      compartment / channel / structure / measure — the parsed axes
      raw       — the original column name
    """
    channel_map = channel_map or {}
    name = str(raw_name).split(' - ')[-1].strip()

    # channel
    m = _CHANNEL_RE.search(name)
    raw_channel = m.group(1) if m else ''
    channel = channel_map.get(raw_channel, raw_channel) or 'signal'
    if raw_channel in ('HOECHST 33342', 'Hoechst', 'DAPI'):
        channel = channel_map.get(raw_channel, 'Hoechst (DNA)')

    # compartment
    compartment, where = 'whole cell', 'the whole cell'
    for key, (short_c, long_c) in _COMPARTMENTS.items():
        if re.search(rf'\b{key} Region\b', name):
            compartment, where = short_c, long_c
            break

    # SER texture suffix -> what structure was measured
    t = re.search(r'SER-(\w+)', name)
    if t and t.group(1) in _TEXTURES:
        structure, structure_expl = _TEXTURES[t.group(1)]
    else:
        structure, structure_expl = '', ''

    # measurement family
    body = name
    if raw_channel:
        body = body.split(raw_channel, 1)[-1]
    body = re.sub(r'SER-\w+', '', body).strip()

    measure, measure_expl, higher = body.lower(), body, 'higher value'
    for rx, fn in _MEASURES:
        mm = rx.search(body)
        if mm:
            measure, measure_expl, higher = fn(mm)
            break

    if structure:
        short = f'{channel} {structure} {measure} — {compartment}'
        explain = (f'{measure_expl.capitalize()} — measuring the {structure_expl} '
                   f'in the {channel} channel, within {where}.')
    else:
        short = f'{channel} {measure} — {compartment}'
        explain = (f'{measure_expl.capitalize()} — in the {channel} channel, '
                   f'within {where}.')

    # the technical name: the original measurement, with only the Orange object
    # prefix stripped and the channel renamed. Nothing is reworded or dropped, so
    # it still matches the CSV column and the instrument's own documentation.
    technical = name.replace(raw_channel, channel) if raw_channel else name

    return dict(short=short, explain=explain, higher=f'Higher = {higher}.',
                technical=technical, compartment=compartment, channel=channel,
                structure=structure or 'overall signal', measure=measure,
                raw=str(raw_name))


# =====================================================================
#  REPLICATE-AWARE MARKER STATISTICS
# =====================================================================

def _auroc_all(ranks, mask, n_total):
    """AUROC of 'in cluster' vs 'rest' for every feature at once, from precomputed
    column ranks. 0.5 = no difference; 0.8 = a cluster cell scores higher than a
    non-cluster cell 80% of the time. Rank-based, so bimodality and outliers
    don't distort it the way a median does."""
    n1 = int(mask.sum())
    n0 = n_total - n1
    if n1 == 0 or n0 == 0:
        return np.full(ranks.shape[1], np.nan)
    return (ranks[mask].sum(axis=0) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def cluster_marker_stats(X, clusters, wells, feature_names, channel_map=None,
                         min_cells_per_well=5, min_wells=3, alpha=0.05):
    """Which features mark each cluster, with replicate-aware significance.

    Effect size is AUROC (cluster cells vs all other cells) — always computed,
    always usable for ranking, and robust to the bimodality that makes a median
    fingerprint misleading.

    Significance is tested at the WELL level, never the cell level: within each
    well we take the median of that well's cluster cells and the median of its
    non-cluster cells, then run a paired t-test on the per-well differences
    across wells. That treats the well as the replicate, so a cluster cannot be
    called significant just because it contains thousands of cells from one well.

    A cluster with too few cells per well to support the test is reported as
    'underpowered' rather than dropped or silently called non-significant —
    small clusters can hold real subpopulations and must stay visible.

    Returns a tidy DataFrame, one row per (cluster, feature).
    """
    from scipy.stats import rankdata, t as _tdist

    X = np.asarray(X, dtype=float)
    clusters = np.asarray(clusters)
    wells = np.asarray(wells).astype(str)
    n_total, n_feat = X.shape
    cluster_ids = sorted(int(c) for c in set(clusters.tolist()) if c >= 0)

    ranks = rankdata(X, axis=0)                      # ties handled properly
    pop_median = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - pop_median), axis=0) * 1.4826
    scale = np.where(mad > 0, mad, np.nanstd(X, axis=0))
    scale = np.where(scale > 0, scale, 1.0)

    well_ids = np.unique(wells)
    rows = []
    for cid in cluster_ids:
        in_c = clusters == cid
        auroc = _auroc_all(ranks, in_c, n_total)
        # robust standardised shift, for readers who want a z-like number
        med_c = np.nanmedian(X[in_c], axis=0)
        shift = (med_c - pop_median) / scale

        # ---- well-level paired test -------------------------------------
        diffs, used = [], 0
        for w in well_ids:
            in_w = wells == w
            a = in_w & in_c
            b = in_w & ~in_c
            if a.sum() >= min_cells_per_well and b.sum() >= min_cells_per_well:
                diffs.append(np.nanmedian(X[a], axis=0) - np.nanmedian(X[b], axis=0))
                used += 1
        if used >= min_wells:
            D = np.vstack(diffs)                     # (wells, features)
            mean_d = np.nanmean(D, axis=0)
            sd_d = np.nanstd(D, axis=0, ddof=1)
            se = sd_d / np.sqrt(used)
            with np.errstate(divide='ignore', invalid='ignore'):
                tstat = np.where(se > 0, mean_d / se, 0.0)
            pvals = 2 * _tdist.sf(np.abs(tstat), df=used - 1)
            testable = True
        else:
            pvals = np.full(n_feat, np.nan)
            testable = False

        rows.append(pd.DataFrame(dict(
            cluster=cid, feature_idx=np.arange(n_feat),
            raw_feature=[str(f) for f in feature_names],
            auroc=auroc, effect=auroc - 0.5, shift=shift,
            n_cells=int(in_c.sum()), n_wells_used=used,
            p_value=pvals, testable=testable,
        )))

    out = pd.concat(rows, ignore_index=True)

    # ---- Benjamini-Hochberg across every testable (cluster, feature) -----
    out['q_value'] = np.nan
    ok = out['p_value'].notna()
    if ok.any():
        p = out.loc[ok, 'p_value'].to_numpy()
        order = np.argsort(p)
        ranked = np.empty_like(p)
        m = len(p)
        ranked[order] = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
        out.loc[ok, 'q_value'] = np.clip(ranked, 0, 1)

    out['status'] = np.where(~out['testable'], 'underpowered',
                     np.where(out['q_value'] < alpha, 'significant', 'ns'))
    out['direction'] = np.where(out['effect'] >= 0, 'up', 'down')

    out.attrs['min_cells_per_well'] = min_cells_per_well
    out.attrs['min_wells'] = min_wells
    out.attrs['alpha'] = alpha

    if channel_map is not None:
        desc = [describe_feature_plain(f, channel_map) for f in feature_names]
        by_idx = {i: d for i, d in enumerate(desc)}
        out['feature'] = out['feature_idx'].map(lambda i: by_idx[i]['short'])
        # the original measurement name, channel-mapped but otherwise untouched,
        # so the exact feature is always recoverable from any plot or export
        out['feature_tech'] = out['feature_idx'].map(lambda i: by_idx[i]['technical'])
        out['explain'] = out['feature_idx'].map(lambda i: by_idx[i]['explain'])
        out['higher'] = out['feature_idx'].map(lambda i: by_idx[i]['higher'])
        out['compartment'] = out['feature_idx'].map(lambda i: by_idx[i]['compartment'])
        out['channel'] = out['feature_idx'].map(lambda i: by_idx[i]['channel'])
        out['structure'] = out['feature_idx'].map(lambda i: by_idx[i]['structure'])
    return out


def permutation_control(X, clusters, wells, feature_names, n_shuffles=1, seed=0, **kw):
    """Negative control: shuffle cluster labels WITHIN each well and re-run the test.

    Shuffling inside wells destroys any real link between a cluster and morphology
    while leaving every well's cluster composition and cell count untouched. If the
    well-level test is honest, almost nothing should survive correction. If instead
    the shuffled run returns a pile of 'significant' markers, the test is inflated
    and the real results cannot be trusted.

    Returns dict(real=, shuffled=[...], testable=, raw_p_rate=[...]).
    """
    clusters = np.asarray(clusters)
    wells = np.asarray(wells).astype(str)
    real = cluster_marker_stats(X, clusters, wells, feature_names, channel_map=None, **kw)
    n_real = int((real.status == 'significant').sum())
    n_testable = int(real.testable.sum())

    rng = np.random.default_rng(seed)
    shuffled, praw = [], []
    for _ in range(int(n_shuffles)):
        perm = clusters.copy()
        for w in np.unique(wells):
            m = wells == w
            perm[m] = rng.permutation(perm[m])
        s = cluster_marker_stats(X, perm, wells, feature_names, channel_map=None, **kw)
        shuffled.append(int((s.status == 'significant').sum()))
        praw.append(float((s.p_value < 0.05).mean()))
    return dict(real=n_real, testable=n_testable, shuffled=shuffled, raw_p_rate=praw)



# =====================================================================
#  2. CLUSTER RANKING + OVERVIEW MARKER HEATMAP
# =====================================================================

# =====================================================================
#  WHICH CLUSTERS ARE WORTH A CLOSER LOOK
# =====================================================================

def cluster_interest(stats, clusters, wells, groups, persistence=None,
                     conc_eff_min=3.0, conc_max_share=0.5):
    """Rank clusters by how much they merit a closer look.

    Deliberately does NOT use cluster size. A small cluster can be a real,
    tightly-defined subpopulation and a large one can be an undifferentiated
    blob, so ranking by size would bury exactly the thing worth finding.
    The score combines three size-free signals:

      tightness  - HDBSCAN persistence: how stable the cluster is
      lopsided   - how far the cluster's group make-up departs from the plate
                   average (a cluster that is 80% LatA when LatA is 20% of all
                   cells is interesting; one matching the background is not)
      spread     - how many wells it is spread across, so a cluster that is
                   really one odd well cannot score highly

    Also flags each cluster `concentrated` with the same rule as the per-well QC
    (Cell 5b): fewer than `conc_eff_min` effective wells, or one well holding more
    than `conc_max_share` of the cluster. Effective wells is 1/sum(share^2), also
    as in Cell 5b, so the card and the QC table quote the same number.

    Returns a DataFrame indexed by cluster, sorted most-interesting first.
    """
    clusters = np.asarray(clusters)
    wells = np.asarray(wells).astype(str)
    groups = np.asarray(groups).astype(str)
    ids = sorted(int(c) for c in set(clusters.tolist()) if c >= 0)

    bg = pd.Series(groups).value_counts(normalize=True)
    rows = []
    for cid in ids:
        m = clusters == cid
        n = int(m.sum())
        comp = pd.Series(groups[m]).value_counts(normalize=True)
        fold = (comp / bg.reindex(comp.index)).replace([np.inf, -np.inf], np.nan)
        top_group = fold.idxmax() if fold.notna().any() else '—'
        top_fold = float(fold.max()) if fold.notna().any() else 1.0
        top_share = float(comp.get(top_group, 0.0))

        wc = pd.Series(wells[m]).value_counts(normalize=True)
        eff_wells = float(1.0 / (wc ** 2).sum()) if len(wc) else 0.0
        max_share = float(wc.max()) if len(wc) else 1.0

        pers = float(persistence[cid]) if (persistence is not None
                                           and cid < len(persistence)) else np.nan
        sub = stats[stats.cluster == cid]
        rows.append(dict(
            cluster=cid, n_cells=n, n_wells=int((wc > 0).sum()),
            eff_wells=eff_wells, max_well_share=max_share,
            concentrated=bool(eff_wells < conc_eff_min or max_share > conc_max_share),
            persistence=pers,
            top_group=top_group, top_fold=top_fold, top_share=top_share,
            n_sig=int((sub.status == 'significant').sum()),
            testable=bool(sub.testable.iloc[0]) if len(sub) else False,
            wells_used=int(sub.n_wells_used.iloc[0]) if len(sub) else 0,
            score=(np.nan_to_num(pers, nan=0.3)
                   * np.log2(max(top_fold, 1.0) + 1e-9)
                   * min(1.0, eff_wells / 3.0)),
        ))
    return pd.DataFrame(rows).set_index('cluster').sort_values('score', ascending=False)


# =====================================================================
#  SECTION 2 - THE OVERVIEW MARKER HEATMAP
# =====================================================================

def marker_heatmap(stats, interest, top_k=3, cluster_order=None, colors=None,
                   title='', subtitle='', corr=None, max_r=0.8):
    """Block-diagonal marker heatmap: every cluster gets an equal band of rows.

    Equal row budget per cluster is the point. Ranking all features on one list
    lets whichever clusters happen to hold the most extreme cells fill the plot
    and leaves the rest looking blank, which is how the old fingerprint hid its
    largest clusters. Here each cluster shows its own best markers regardless.
    """
    ids = list(cluster_order) if cluster_order is not None else list(interest.index)

    # each feature is owned by the cluster where it separates most strongly,
    # so a row appears once rather than repeating across several blocks
    cand = []
    for cid in ids:
        sub = stats[stats.cluster == cid].copy()
        sig = sub[sub.status == 'significant']
        pool = sig if len(sig) >= top_k else sub
        pool = pool.reindex(pool['effect'].abs().sort_values(ascending=False).index)
        # drop near-duplicates so a cluster's band shows top_k distinct findings,
        # not the same measurement repeated at several thresholds
        cand.extend(_pick_distinct(pool, top_k, corr, max_r).feature_idx.tolist())
    cand = list(dict.fromkeys(cand))

    wide = stats[stats.feature_idx.isin(cand)].pivot(
        index='feature_idx', columns='cluster', values='effect').reindex(columns=ids)
    owner = wide.abs().idxmax(axis=1)
    rank = wide.abs().max(axis=1)
    row_order = (pd.DataFrame({'owner': owner, 'rank': rank})
                 .assign(pos=lambda d: d.owner.map({c: i for i, c in enumerate(ids)}))
                 .sort_values(['pos', 'rank'], ascending=[True, False]).index)
    wide = wide.reindex(row_order)

    uniq = stats.drop_duplicates('feature_idx').set_index('feature_idx')
    names, expl = uniq['feature'], uniq['explain']
    tech = uniq['feature_tech'] if 'feature_tech' in uniq else names

    # Rows are keyed by feature index, not by their label, so the displayed name
    # can be swapped (plain / technical / both) without touching any trace data.
    y_keys = [f'f{int(i)}' for i in wide.index]
    labels = dict(
        plain=[str(names.get(i, i)) for i in wide.index],
        technical=[str(tech.get(i, i)) for i in wide.index],
        both=[f'{names.get(i, i)}<br><span style="font-size:9px;color:#8a8f96">'
              f'{tech.get(i, i)}</span>' for i in wide.index],
    )
    # both names folded into one lowercase string per row, so the search box
    # finds a feature whichever naming the reader has on screen
    search = [f'{names.get(i, "")} {tech.get(i, "")}'.lower() for i in wide.index]

    # Column headers carry the cluster's identity, but group labels like
    # "Fhod3LV_SMIF" collide once there are many narrow columns -- so shrink and
    # elide them here, and widen the columns below. The full name is in the hover
    # and on the cluster's card either way.
    def _elide(s, n=15):
        s = str(s)
        return s if len(s) <= n else s[:n - 1] + '…'

    xlab = []
    for c in ids:
        r = interest.loc[c]
        warn = '' if r.testable else ' ⚠'
        xlab.append(f'C{c}{warn}<br><span style="font-size:9px">{int(r.n_cells):,} cells'
                    f'<br>{_elide(r.top_group)}</span>')

    hover = np.empty(wide.shape, dtype=object)
    qmat = stats.pivot(index='feature_idx', columns='cluster',
                       values='q_value').reindex(index=wide.index, columns=ids)
    amat = stats.pivot(index='feature_idx', columns='cluster',
                       values='auroc').reindex(index=wide.index, columns=ids)
    for i, fi in enumerate(wide.index):
        for j, c in enumerate(ids):
            q = qmat.iloc[i, j]
            qs = 'not testable' if pd.isna(q) else f'q = {q:.1e}'
            # hover always carries both names, whichever the axis is showing
            hover[i, j] = (f'<b>{_html.escape(str(names.get(fi, "")))}</b><br>'
                           f'<i>{_html.escape(str(tech.get(fi, "")))}</i><br>'
                           f'{_html.escape(str(expl.get(fi, "")))}<br><br>'
                           f'Cluster {c}: AUROC {amat.iloc[i, j]:.2f} &nbsp; {qs}')

    fig = go.Figure(go.Heatmap(
        z=wide.values, x=xlab, y=y_keys, customdata=hover,
        colorscale='RdBu_r', zmid=0, zmin=-0.4, zmax=0.4,
        # title rotated alongside the bar and tick labels kept to one line each --
        # a top-anchored title collides with the topmost tick label
        colorbar=dict(title=dict(text='compared with all other cells', side='right'),
                      thickness=14, len=0.62, y=0.5, yanchor='middle',
                      tickvals=[-0.4, -0.2, 0, 0.2, 0.4],
                      ticktext=['much lower', 'lower', 'same', 'higher', 'much higher'],
                      tickfont=dict(size=10)),
        hovertemplate='%{customdata}<extra></extra>',
    ))

    # a dot marks "this really is a marker" - survived well-level testing
    sx, sy = [], []
    smat = stats.pivot(index='feature_idx', columns='cluster',
                       values='status').reindex(index=wide.index, columns=ids)
    for i in range(smat.shape[0]):
        for j in range(smat.shape[1]):
            if smat.iloc[i, j] == 'significant':
                sx.append(xlab[j])
                sy.append(y_keys[i])
    fig.add_trace(go.Scatter(x=sx, y=sy, mode='markers', showlegend=False,
                             hoverinfo='skip',
                             marker=dict(symbol='circle', size=4, color='#111',
                                         line=dict(width=0))))

    shapes = []
    pos = {c: i for i, c in enumerate(ids)}
    owner_seq = [pos[owner[i]] for i in wide.index]
    for k in range(1, len(owner_seq)):
        if owner_seq[k] != owner_seq[k - 1]:
            shapes.append(dict(type='line', xref='paper', yref='y',
                               x0=0, x1=1, y0=k - 0.5, y1=k - 0.5,
                               line=dict(color='#222', width=3)))
    shapes.append(dict(type='rect', xref='paper', yref='paper', x0=0, y0=0, x1=1, y1=1,
                       line=dict(color='#222', width=1.5), fillcolor='rgba(0,0,0,0)'))

    fig.update_layout(
        title=dict(text=f'{title}<br><sup>{subtitle}</sup>', x=0.01, xanchor='left'),
        width=max(760, 112 * len(ids) + 440), height=max(460, 21 * len(y_keys) + 220),
        xaxis=dict(side='top', tickangle=0, tickfont=dict(size=11),
                   automargin=True),
        yaxis=dict(autorange='reversed', tickfont=dict(size=10),
                   tickmode='array', tickvals=y_keys, ticktext=labels['plain']),
        paper_bgcolor='white', plot_bgcolor='white',
        margin=dict(l=430, r=40, t=150, b=30), shapes=shapes,
    )
    return fig, dict(kind='heatmap', keys=y_keys, labels=labels, search=search)



# =====================================================================
#  3. PER-CLUSTER DRILL-DOWN CARDS
# =====================================================================

def _q_str(q, status):
    if status == 'underpowered':
        return 'not testable'
    if pd.isna(q):
        return 'n/a'
    return f'q={q:.1e}' if q < ALPHA else f'q={q:.2f} (n.s.)'


def _pick_distinct(cand, k, corr, max_r):
    """Walk down the ranked list, skipping features that say the same thing as one
    already chosen.

    Imaging panels carry families of near-identical measurements -- the same
    'clumpiness' at four brightness thresholds, for instance. Without this guard the
    eight slots on a card fill up with four restatements of one finding and the
    cluster looks far less varied than it is.
    """
    if corr is None or not len(cand):
        return cand.head(k)
    keep = []
    for idx, fi in zip(cand.index, cand.feature_idx.to_numpy()):
        if all(abs(corr[fi, kept]) <= max_r for kept in keep):
            keep.append(int(fi))
            if len(keep) >= k:
                break
    chosen = set(keep)
    return cand[cand.feature_idx.isin(chosen)].head(k)


def top_markers(stats, cid, k=8, corr=None, max_r=0.8):
    """Top k features higher in the cluster and top k lower, ranked by effect size.
    Significant ones first, so a cluster that has real markers leads with them.
    Near-duplicate features are skipped (see _pick_distinct)."""
    sub = stats[stats.cluster == cid].copy()
    sub['sig'] = (sub.status == 'significant').astype(int)
    sub['mag'] = sub.effect.abs()
    up = sub[sub.direction == 'up'].sort_values(['sig', 'mag'], ascending=False)
    dn = sub[sub.direction == 'down'].sort_values(['sig', 'mag'], ascending=False)
    return (_pick_distinct(up, k, corr, max_r), _pick_distinct(dn, k, corr, max_r))


def cluster_sentence(stats, cid, info, corr=None, max_r=0.8):
    """One plain-English sentence describing the cluster, built from its own numbers."""
    up, dn = top_markers(stats, cid, k=3, corr=corr, max_r=max_r)
    grp = _html.escape(str(info.top_group))
    bits = []
    if info.top_share >= 0.5:
        bits.append(f'Mostly <b>{grp}</b> cells ({info.top_share:.0%} of the cluster, '
                    f'{info.top_fold:.1f}× more than expected)')
    elif info.top_fold >= 1.25:
        # high fold on a modest share still matters: with many groups on the plate
        # no single one needs a majority to be strongly over-represented
        bits.append(f'Most over-represented treatment is <b>{grp}</b> '
                    f'({info.top_share:.0%} of the cluster, {info.top_fold:.1f}× '
                    f'more than its share of the plate)')
    else:
        bits.append('Its make-up roughly matches the plate as a whole '
                    '(no treatment is over-represented)')
    if len(up):
        bits.append('shows <b>higher</b> ' + ', '.join(
            _html.escape(str(f)) for f in up.feature.head(2)))
    if len(dn):
        bits.append('and <b>lower</b> ' + ', '.join(
            _html.escape(str(f)) for f in dn.feature.head(2)))
    tail = ('. These are effect sizes only — this cluster has too few cells per '
            'well to test, so treat them as a lead, not a result.'
            if not info.testable else
            f'. {int(info.n_sig)} features pass well-level testing.')
    return '; '.join(bits) + tail


def marker_bars(stats, cid, k=8, corr=None, max_r=0.8):
    """Horizontal effect-size bars: how separable the cluster is on each feature."""
    up, dn = top_markers(stats, cid, k, corr=corr, max_r=max_r)
    d = pd.concat([dn.iloc[::-1], up.iloc[::-1]])
    # rows keyed by feature index so the displayed name can be swapped
    # (plain / technical / both) without rebuilding the figure
    keys, vals, cols, hov, search = [], [], [], [], []
    labels = dict(plain=[], technical=[], both=[])
    for _, r in d.iterrows():
        mark = ('● ' if r.status == 'significant'
                else '⚠ ' if r.status == 'underpowered' else '')
        tech = str(getattr(r, 'feature_tech', r.feature))
        labels['plain'].append(mark + str(r.feature))
        labels['technical'].append(mark + tech)
        labels['both'].append(f'{mark}{r.feature}<br>'
                              f'<span style="font-size:9px;color:#8a8f96">{tech}</span>')
        keys.append(f'f{int(r.feature_idx)}')
        search.append(f'{r.feature} {tech}'.lower())
        vals.append(float(r.effect))
        cols.append(UP_C if r.effect >= 0 else DN_C)
        hov.append(f'<b>{_html.escape(str(r.feature))}</b><br>'
                   f'<i>{_html.escape(tech)}</i><br>'
                   f'{_html.escape(str(r.explain))}<br>{_html.escape(str(r.higher))}<br><br>'
                   f'AUROC {r.auroc:.2f} — a cluster cell scores higher than a '
                   f'non-cluster cell {r.auroc:.0%} of the time<br>{_q_str(r.q_value, r.status)}')
    fig = go.Figure(go.Bar(
        x=vals, y=keys, orientation='h', marker_color=cols,
        customdata=hov, hovertemplate='%{customdata}<extra></extra>'))
    fig.update_layout(
        xaxis=dict(title='separation from all other cells (AUROC − 0.5)',
                   range=[-0.5, 0.5], zeroline=True, zerolinecolor='#888',
                   tickvals=[-0.5, -0.25, 0, 0.25, 0.5],
                   ticktext=['much lower', 'lower', 'same', 'higher', 'much higher']),
        yaxis=dict(tickfont=dict(size=10), automargin=True, tickmode='array',
                   tickvals=keys, ticktext=labels['plain']),
        height=max(300, 26 * len(keys) + 90), width=640,
        margin=dict(l=10, r=20, t=10, b=50),
        paper_bgcolor='white', plot_bgcolor='white', bargap=0.25, showlegend=False)
    return fig, dict(kind='bar', keys=keys, labels=labels, search=search)


def marker_distributions(X, clusters, stats, cid, feature_cols, n=4,
                         corr=None, max_r=0.8):
    """Actual value distributions, cluster vs everything else, for the top features.

    A median can sit in the trough between two peaks and describe a cell state that
    does not exist in the cluster. Showing the distribution makes a split cluster or
    a hidden subpopulation visible instead of averaging it away.
    """
    up, dn = top_markers(stats, cid, k=n, corr=corr, max_r=max_r)
    pick = pd.concat([up, dn]).sort_values(
        'effect', key=lambda s: s.abs(), ascending=False).head(n)
    if not len(pick):
        return None, None
    m = clusters == cid

    def _clip(s, n=46):
        s = str(s)
        return s if len(s) <= n else s[:n] + '…'

    labels = dict(
        plain=[_clip(r.feature) for _, r in pick.iterrows()],
        technical=[_clip(getattr(r, 'feature_tech', r.feature)) for _, r in pick.iterrows()],
        both=[f'{_clip(r.feature, 38)}<br><span style="font-size:8px;color:#8a8f96">'
              f'{_clip(getattr(r, "feature_tech", r.feature), 44)}</span>'
              for _, r in pick.iterrows()],
    )
    fig = make_subplots(rows=1, cols=len(pick), subplot_titles=labels['plain'])
    # bin in numpy and plot bars, rather than shipping every cell value to the
    # browser -- go.Histogram would embed the whole feature column per panel and
    # inflate the report from a few MB to tens of MB.
    for j, (_, r) in enumerate(pick.iterrows(), start=1):
        v = np.asarray(X[:, int(r.feature_idx)], dtype=float)
        lo, hi = np.nanpercentile(v, [1, 99])
        if not np.isfinite([lo, hi]).all() or hi <= lo:
            lo, hi = np.nanmin(v), np.nanmax(v) + 1e-9
        edges = np.linspace(lo, hi, 41)
        mid = (edges[:-1] + edges[1:]) / 2
        w = edges[1] - edges[0]
        for vals, colr, nm in ((v[~m], '#b8b8b8', 'all other cells'),
                               (v[m], UP_C if r.effect >= 0 else DN_C, 'this cluster')):
            vals = vals[np.isfinite(vals)]
            dens, _ = np.histogram(vals, bins=edges, density=True)
            fig.add_trace(go.Bar(x=mid, y=dens, width=w, marker_color=colr,
                                 opacity=0.75 if nm.startswith('all') else 0.65,
                                 name=nm, showlegend=(j == 1), marker_line_width=0,
                                 hovertemplate=f'{nm}<extra></extra>'), 1, j)
    fig.update_annotations(font_size=9)
    fig.update_layout(barmode='overlay', height=210, width=1000,
                      margin=dict(l=40, r=10, t=34, b=30),
                      paper_bgcolor='white', plot_bgcolor='white',
                      legend=dict(orientation='h', y=-0.22, x=0, font=dict(size=10)))
    fig.update_yaxes(showticklabels=False, title=None)
    fig.update_xaxes(tickfont=dict(size=8), title=None)
    return fig, dict(kind='anno', labels=labels)


# ---- Histograms as files (UMAP Engine Cell 6b) ------------------------------
# The cards show four distributions each. These write one SVG per feature to disk,
# so a cluster can be looked at feature by feature, dropped into slides, or
# searched by name. Same statistics as the report -- nothing is recomputed.

_BAD_FS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _safe_filename(name, maxlen=80):
    """Feature names carry slashes and brackets; Windows refuses those in a path."""
    s = re.sub(r'\s+', ' ', _BAD_FS.sub('-', str(name))).strip(' .')
    return s[:maxlen].rstrip(' .') or 'feature'


def _mpl_color(c, default=UP_C):
    """Plotly palettes hand out 'rgb(127, 60, 141)' strings, which matplotlib
    rejects; convert those to hex and pass everything else through."""
    if c is None:
        return default
    m = re.match(r'rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)', str(c))
    return '#{:02x}{:02x}{:02x}'.format(*map(int, m.groups())) if m else c


def _hist_rows(stats, cid, mode, corr=None, max_r=0.8):
    """The ranked features for one cluster's folder.

    mode = a number   top N: half higher, half lower, near-duplicates skipped,
                      significant ones first (the same picking as the cards)
    mode = 'significant'  every significant feature, no duplicate filter
    mode = 'all'          every feature
    """
    sub = stats[stats.cluster == cid].copy()
    sub['sig'] = (sub.status == 'significant').astype(int)
    sub['mag'] = sub.effect.abs()
    if mode == 'significant':
        sub = sub[sub.sig == 1]
    elif mode != 'all':
        n = int(mode)
        up, dn = top_markers(stats, cid, k=(n + 1) // 2, corr=corr, max_r=max_r)
        keep = pd.concat([up.head((n + 1) // 2), dn.head(n // 2)]).feature_idx
        sub = sub[sub.feature_idx.isin(keep)]
    return sub.sort_values(['sig', 'mag'], ascending=False)


def _stat_line(r, cid=None):
    """'higher in cluster 3 · AUROC 0.81 · q=2.1e-05' -- or n.s. / not testable."""
    who = f'C{cid} ' if cid is not None else ''
    if r.status == 'underpowered':
        return f'{who}not testable (too few cells per well)'
    side = 'higher' if r.effect >= 0 else 'lower'
    return f'{who}{side} · AUROC {r.auroc:.2f} · {_q_str(r.q_value, r.status)}'


def export_histograms(out_dir, stats, X, clusters, cluster_ids, colors, mode=20,
                      corr=None, max_r=0.8, xlabel='value'):
    """One SVG per feature: a folder per cluster (that cluster vs all other cells),
    plus a combined folder overlaying every listed cluster when there are two or more.

    Histograms are of CELLS; the significance on each image is the WELL-level test
    from cluster_marker_stats, so a pretty separation that did not replicate across
    wells still says n.s. Text is kept as text (Arial) so titles stay editable in
    PowerPoint or Illustrator. Each folder also gets index.csv to search by name.
    Re-running replaces that folder's SVGs, so modes never mix.
    Returns {folder name: number of files written}.
    """
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    X = np.asarray(X, dtype=float)
    clusters = np.asarray(clusters)
    cluster_ids = [int(c) for c in cluster_ids]
    rows = {c: _hist_rows(stats, c, mode, corr, max_r) for c in cluster_ids}
    by_cf = stats.set_index(['cluster', 'feature_idx'])

    jobs = [(f'cluster_{c}', [c], rows[c]) for c in cluster_ids]
    if len(cluster_ids) >= 2:
        # union of the per-cluster lists, ranked by the strongest cluster for each
        u = pd.concat(rows.values())
        u = (u.sort_values(['sig', 'mag'], ascending=False)
              .drop_duplicates('feature_idx'))
        jobs.append(('combined_' + '-'.join(map(str, cluster_ids)), cluster_ids, u))

    written = {}
    rc = {'svg.fonttype': 'none', 'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 9}
    with rc_context(rc):
        for folder, cids, feats in jobs:
            path = os.path.join(out_dir, folder)
            os.makedirs(path, exist_ok=True)
            for f in os.listdir(path):
                if f.endswith('.svg') or f == 'index.csv':
                    os.remove(os.path.join(path, f))
            in_any = np.isin(clusters, cids)
            width = max(2, len(str(len(feats))))
            used, index = set(), []
            for rank, (_, r) in enumerate(feats.iterrows(), start=1):
                fi = int(r.feature_idx)
                v = X[:, fi]
                lo, hi = np.nanpercentile(v, [1, 99])
                if not np.isfinite([lo, hi]).all() or hi <= lo:
                    lo, hi = np.nanmin(v), np.nanmax(v) + 1e-9
                edges = np.linspace(lo, hi, 41)

                fig = Figure(figsize=(5.2, 3.6))
                ax = fig.add_subplot()
                rest = v[~in_any]
                rest = rest[np.isfinite(rest)]
                if len(rest):
                    d, _ = np.histogram(rest, bins=edges, density=True)
                    ax.stairs(d, edges, fill=True, color='#c8c8c8', alpha=0.7,
                              label=f'all other cells (n={len(rest):,})')
                lines = []
                for c in cids:
                    vals = v[clusters == c]
                    vals = vals[np.isfinite(vals)]
                    col = _mpl_color(colors.get(c))
                    d, _ = np.histogram(vals, bins=edges, density=True)
                    ax.stairs(d, edges, fill=True, color=col, alpha=0.30)
                    ax.stairs(d, edges, color=col, linewidth=1.4,
                              label=f'cluster {c} (n={len(vals):,})')
                    sr = by_cf.loc[(c, fi)]
                    lines.append(_stat_line(sr, c if len(cids) > 1 else None))
                ax.set_title(f'{r.feature}\n', fontsize=10, fontweight='bold', loc='left')
                ax.text(0, 1.015, r.feature_tech, transform=ax.transAxes,
                        fontsize=7, color='#777777', va='bottom')
                fig.text(0.01, 0.01, '\n'.join(lines) + '   (each vs all other cells; '
                         'q from the well-level test)', fontsize=7.5, va='bottom')
                ax.set_xlabel(xlabel, fontsize=8)
                ax.set_yticks([])
                ax.set_ylabel('share of cells', fontsize=8)
                for s in ('top', 'right'):
                    ax.spines[s].set_visible(False)
                ax.legend(fontsize=7, frameon=False, loc='upper right')
                fig.subplots_adjust(left=0.08, right=0.98, top=0.80,
                                    bottom=0.20 + 0.04 * (len(lines) - 1))

                name = _safe_filename(r.feature)
                if name.lower() in used:            # two features can share a plain name
                    name = f'{name} ({fi})'
                used.add(name.lower())
                fname = f'{rank:0{width}d}_{name}.svg'
                fig.savefig(os.path.join(path, fname), format='svg')

                rec = dict(rank=rank, file=fname, feature=r.feature,
                           feature_tech=r.feature_tech, raw_feature=r.raw_feature)
                for c in cids:
                    sr = by_cf.loc[(c, fi)]
                    rec.update({f'auroc_C{c}': round(float(sr.auroc), 3),
                                f'q_C{c}': sr.q_value, f'status_C{c}': sr.status})
                index.append(rec)
            pd.DataFrame(index).to_csv(os.path.join(path, 'index.csv'), index=False)
            written[folder] = len(index)
    return written


def umap_thumb(embedding, clusters, cid, color='#c0392b', max_bg=3000, seed=0):
    """Small UMAP with this cluster picked out against everything else.

    Orientation, mainly: a card tells you what a cluster looks like, this tells you
    where it sits. A cluster split across two ends of the map means something quite
    different from one tight blob, and that is invisible from the numbers alone.
    """
    if embedding is None:
        return None
    E = np.asarray(embedding)
    m = np.asarray(clusters) == cid
    bg = np.flatnonzero(~m)
    if len(bg) > max_bg:      # thin the grey backdrop; it is context, not data
        bg = np.random.default_rng(seed).choice(bg, max_bg, replace=False)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=E[bg, 0], y=E[bg, 1], mode='markers', hoverinfo='skip', showlegend=False,
        marker=dict(size=2, color='#dcdde0')))
    fig.add_trace(go.Scattergl(
        x=E[m, 0], y=E[m, 1], mode='markers', hoverinfo='skip', showlegend=False,
        marker=dict(size=3, color=color, opacity=0.85)))
    fig.update_layout(
        width=250, height=250, margin=dict(l=4, r=4, t=4, b=4),
        paper_bgcolor='white', plot_bgcolor='white',
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor='x'))
    return fig


def involvement(stats, cid):
    """Which compartment and channel this cluster's differences live in.

    Counts how many features per compartment x channel came out significant and
    which way they went. Counting avoids the trap of averaging signed z-scores
    over a mixed bag of features, where ups and downs cancel to nothing.
    """
    sub = stats[stats.cluster == cid]
    if not len(sub):
        return None
    g = sub.groupby(['compartment', 'channel'])
    tot = g.size().unstack(fill_value=0)
    up = g.apply(lambda d: int(((d.status == 'significant') & (d.direction == 'up')).sum()),
                 include_groups=False).unstack(fill_value=0)
    dn = g.apply(lambda d: int(((d.status == 'significant') & (d.direction == 'down')).sum()),
                 include_groups=False).unstack(fill_value=0)
    net = (up - dn) / tot.replace(0, np.nan)
    text = (up.astype(str) + '↑ ' + dn.astype(str) + '↓'
            + '<br><span style="font-size:8px">of ' + tot.astype(str) + '</span>')
    fig = go.Figure(go.Heatmap(
        z=net.values, x=list(net.columns), y=list(net.index),
        text=text.values, texttemplate='%{text}', textfont=dict(size=9),
        colorscale='RdBu_r', zmid=0, zmin=-1, zmax=1, showscale=False,
        hovertemplate='%{y} · %{x}<br>%{text}<extra></extra>'))
    fig.update_layout(height=max(180, 42 * len(net.index) + 60), width=430,
                      xaxis=dict(side='top', tickfont=dict(size=9)),
                      yaxis=dict(autorange='reversed', tickfont=dict(size=9)),
                      margin=dict(l=80, r=10, t=44, b=10),
                      paper_bgcolor='white', plot_bgcolor='white')
    return fig



# =====================================================================
#  4. SINGLE-PAGE REPORT ASSEMBLY
# =====================================================================

_CSS = """
*{box-sizing:border-box}
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f4f5f7;color:#1b1b1b}
.wrap{max-width:1500px;margin:0 auto;padding:22px}
h1{font-size:23px;margin:0 0 4px}
h2{font-size:19px;margin:0 0 3px}
.sub{color:#666;font-size:13px;margin-bottom:16px}
section{background:#fff;border:1px solid #e0e2e6;border-radius:9px;padding:20px;margin-bottom:22px}
.read{background:#eef4fb;border-left:4px solid #2471a3;padding:11px 15px;margin:12px 0 18px;
      font-size:13.5px;line-height:1.65;border-radius:0 5px 5px 0}
.read b{color:#14456b}
.card{border:1px solid #dfe1e5;border-radius:9px;margin-bottom:13px;overflow:hidden;background:#fff}
.card>summary{cursor:pointer;padding:13px 17px;list-style:none;display:flex;
              align-items:center;gap:13px;background:#fafbfc}
.card>summary::-webkit-details-marker{display:none}
.card[open]>summary{border-bottom:1px solid #e6e8eb}
.swatch{width:13px;height:34px;border-radius:3px;flex:none}
.ctitle{font-weight:650;font-size:16px;white-space:nowrap}
.meta{color:#5a5f66;font-size:12.5px;line-height:1.5}
.pill{display:inline-block;padding:1px 8px;border-radius:11px;font-size:11px;
      font-weight:600;margin-left:7px;vertical-align:1px}
.pill.ok{background:#e3f4e8;color:#1e6b38}
.pill.warn{background:#fdf0dc;color:#8a5200}
.pill.bad{background:#fde2e2;color:#9b1c1c}
.body{padding:15px 17px 20px}
.summ{font-size:14px;line-height:1.7;margin-bottom:15px;padding:11px 14px;
      background:#fbfbfc;border-radius:6px;border:1px solid #eceef0}
.row{display:flex;gap:22px;flex-wrap:wrap;align-items:flex-start}
.lbl{font-size:11.5px;font-weight:700;color:#444;text-transform:uppercase;
     letter-spacing:.5px;margin:6px 0 4px}
.legend{font-size:12px;color:#666;margin-top:9px}
.key{display:inline-block;margin-right:15px}
.tog{padding:2px 9px;font-size:12px;cursor:pointer;border:1px solid #bbb;
     border-radius:3px;background:#fff}
.tog:hover{background:#eee}
.read p{margin:0 0 10px}
.read p:last-child{margin-bottom:0}
.namebar{background:#fff;border:1px solid #e0e2e6;border-radius:9px;padding:11px 16px;
         margin-bottom:22px;font-size:13px;display:flex;align-items:center;gap:15px;
         flex-wrap:wrap}
.namebar label{cursor:pointer;display:inline-flex;align-items:center;gap:5px}
.namebar .hint{color:#777;font-size:12px;flex:1 1 340px;line-height:1.5}
</style>"""

_HOWTO_HEAT = """
<div class="read">
<b>How to read this.</b> Every cluster gets its own band of rows, so each one shows
its own best features no matter how big or small it is. Rows are the features that
separate that cluster most strongly from all other cells.
<br><br>
<b>Colour</b> is how far the cluster sits from everything else on that feature
&mdash; red means the cluster is higher, blue means lower, white means no difference.
It is an AUROC: dark red means that if you picked one cell from this cluster and one
from anywhere else, the cluster cell is higher almost every time.
<br><br>
<b>A black dot</b> means that difference survived a statistical test done
<b>well by well</b>, so it is not just a handful of cells from one well driving it.
No dot means the difference is real in the data shown but did not pass that test.
<br><br>
<b>A &#9888; in a column header</b> means the cluster has too few cells in any one well
to run the test at all. Its colours are still meaningful as leads &mdash; small
clusters are often the interesting ones &mdash; but nothing in that column is confirmed.
</div>"""

_HOWTO_CARD = """
<div class="read">
<b>How to read a card.</b> Each card opens up one cluster.
<br><br>
<b>The bars</b> show the features that most separate this cluster from every other
cell, higher in red and lower in blue. The bar length is how cleanly the two groups
separate: a bar reaching "much higher" means almost every cell in the cluster beats
almost every cell outside it. <b>&#9679;</b> marks a feature that passed well-level
testing; <b>&#9888;</b> marks one that could not be tested. Hover any bar for a plain
description of what the feature measures and what a higher value means.
<br><br>
<b>The distribution strips</b> show the actual spread of values, this cluster against
everything else. Look at these before trusting any single number: if the cluster's
curve has two humps, the cluster holds two different cell states and its average
describes neither of them.
<br><br>
<b>The region grid</b> counts how many features came out significant in each part of
the cell and each stain, split into up (&uarr;) and down (&darr;). It answers
"where in the cell is this cluster different", without letting ups and downs cancel out.
<br><br>
<b>The badges in the header</b> are a quick trust check; hover them for the numbers.
<b>Seen across many wells</b> means the cluster turns up in several wells, so no single
well can explain it. <b>&#9888; Mostly from one or two wells</b> means it could be one
odd well rather than real biology &mdash; check the quality section at the bottom before
reading much into it. <b>Too few cells per well to test</b> means the effect sizes are shown but nothing could be tested for significance.
</div>"""


def methods_block(stats, interest, control=None, alpha=0.05):
    """A plain-English account of how the numbers were produced, written from the
    run's own figures. Doubles as a methods paragraph and as the answer to anyone
    in a talk who asks what 'significant' means here."""
    a = stats.attrs
    mcw, mw = a.get('min_cells_per_well', 5), a.get('min_wells', 3)
    n_sig = int((stats.status == 'significant').sum())
    n_test = int(stats.testable.sum())
    n_under = int((stats.status == 'underpowered').sum())
    n_cl = len(interest)
    n_untested_cl = int((~interest.testable).sum())
    n_feat = stats.feature_idx.nunique()

    ctrl = ''
    if control:
        sh = control['shuffled']
        ctrl = (f'<p><b>Negative control for this run.</b> Cluster labels were shuffled '
                f'<i>within each well</i> {len(sh)} time(s) and the whole test re-run. '
                f'That breaks any real link between a cluster and morphology while leaving '
                f'each well’s cluster make-up untouched, so a trustworthy test should '
                f'find almost nothing. It returned '
                f'<b>{", ".join(str(s) for s in sh)}</b> significant '
                f'{"marker" if max(sh) == 1 else "markers"}, against '
                f'<b>{control["real"]:,}</b> in the real data. Uncorrected p&lt;0.05 came out at '
                f'{", ".join(f"{r:.3f}" for r in control["raw_p_rate"])} '
                f'(expected ≈ 0.05 if the test is neither inflated nor conservative).</p>')

    return f"""
<section>
  <h2>How these numbers were produced</h2>
  <div class="read" style="background:#fafbfc;border-left-color:#999">
  <p><b>What each cluster is compared against.</b> Every cluster is compared with
  <i>all other cells in the experiment</i>, one feature at a time.</p>

  <p><b>The effect size.</b> The headline number is an AUROC. Pick one cell from the
  cluster and one from anywhere else: AUROC is the chance the cluster cell has the
  higher value. 0.5 means no difference at all, 0.8 means it wins 80% of the time.
  It is built from ranks, so a lopsided or two-humped distribution does not distort
  it the way an average would.</p>

  <p><b>How significance was decided.</b> Not cell by cell &mdash; cells in the same
  well are not independent, and treating them as if they were would make almost
  everything look significant. Instead, within each well we take the median of that
  well&rsquo;s cluster cells and the median of its non-cluster cells, and compare the
  two across wells with a paired t-test. <b>The well is the replicate.</b> A well
  counts only if it holds at least {mcw} cells on each side, and a cluster is only
  tested if at least {mw} wells qualify. p-values are corrected across all
  {n_test:,} tests by Benjamini&ndash;Hochberg; <b>q &lt; {alpha}</b> counts as significant.</p>

  <p><b>What the three states mean.</b> Of {n_feat:,} features across {n_cl} clusters:
  <b>{n_sig:,}</b> are significant, <b>{n_under:,}</b> could not be tested, and the rest
  were tested and came out non-significant. {n_untested_cl} of {n_cl} clusters are
  spread too thinly across wells to test at all. Those clusters still show effect
  sizes and are still ranked &mdash; a small cluster is often the interesting one, and
  reporting it as &ldquo;not tested&rdquo; is very different from reporting it as
  &ldquo;nothing there&rdquo;.</p>

  <p><b>Which clusters are shown first.</b> Ranked by stability, how lopsided the
  treatment make-up is, and how many wells the cluster spans. <b>Cluster size is not
  part of that score</b>, so a small, tight, treatment-specific cluster outranks a
  large undifferentiated one.</p>
  {ctrl}
  <p><b>What &ldquo;significant&rdquo; can and cannot tell you.</b> The clusters were
  drawn using these same features, so cells inside a cluster will always differ from
  cells outside it to some degree &mdash; that is how the cluster got its edges. (This
  is known as <i>double dipping</i>; single-cell RNA-seq has the same problem.) So a
  &#9679; means <i>the difference is consistent from well to well</i>; it is
  <b>not</b> evidence that the cluster is a real, separate population. The shuffle
  test above only shows the statistics are not broken &mdash; it cannot show that a
  cluster is real. The evidence for that comes from things the clustering never saw
  or could not force: <b>treatment enrichment</b> (treatment labels were not used to
  make the clusters), <b>being seen across many wells</b>, <b>stability</b>, and
  <b>turning up again</b> at different UMAP settings. Cell shape mostly varies
  gradually, so most clusters are best read as a region along that gradient: trust
  which way its cells differ and which treatments push cells there, not its exact
  boundary or cell count.</p>
  </div>
</section>"""


def _fig(fig, div_id=None, **kw):
    if fig is None:
        return ''
    if div_id:
        kw['div_id'] = div_id
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={'displaylogo': False}, **kw)


class _NameRegistry:
    """Collects per-figure label sets and searchable text, so the name switch and
    the search box at the top of the page can drive every plot at once."""

    def __init__(self):
        self.figs = {}    # div id -> {kind, keys, labels, search}
        self._n = 0

    def add(self, prefix, meta):
        self._n += 1
        div_id = f'{prefix}{self._n}'
        if meta:
            self.figs[div_id] = meta
        return div_id

    def as_json(self):
        return _json.dumps(self.figs)

    @staticmethod
    def all_features_json(stats):
        """Every feature in the panel, lowercased. Lets the search box say how many
        features exist that match, not just how many happen to be on screen -- so a
        search that returns nothing visible can still say 'these exist, they just
        aren't among the top markers'."""
        u = stats.drop_duplicates('feature_idx')
        tech = u['feature_tech'] if 'feature_tech' in u else u['feature']
        return _json.dumps([f'{a} {b}'.lower() for a, b in zip(u['feature'], tech)])


def feature_correlation(X):
    """Feature-by-feature correlation, used to stop near-duplicate measurements
    from filling every slot on a card."""
    Xs = np.asarray(X, dtype=float)
    Xs = Xs - np.nanmean(Xs, axis=0)
    sd = np.nanstd(Xs, axis=0)
    Xs = Xs / np.where(sd > 0, sd, 1.0)
    Xs = np.nan_to_num(Xs)
    return (Xs.T @ Xs) / max(len(Xs) - 1, 1)


def build_report(path, stats, interest, X_raw, clusters, feature_cols, colors,
                 dataset_name='', params_line='', heatmap_top_k=3,
                 robust_only=True, persistence_cut=0.10, n_expand=4,
                 extra_sections=(), cluster_notes=None, corr=None, max_r=0.8,
                 embedding=None, control=None, pairs=None, pair_top_k=8,
                 trailing_sections=()):
    """Write the single-page report: overview heatmap + one card per cluster.

    `pairs` is the output of `compare_pairs`; when given, a "compare two clusters"
    panel is added so you can ask how two clusters differ from EACH OTHER rather
    than from the background.

    `extra_sections` go at the top and carry their own numbers in the title;
    `trailing_sections` go at the bottom, just above the methods, and are numbered
    here (the caller can't know how many built-in sections came before). Both are
    (title, subtitle, html) tuples, and None entries are skipped.

    `cluster_notes` is an optional Series indexed by cluster id; each note is
    shown as an extra line under that cluster's summary sentence.
    """
    if corr is None:
        corr = feature_correlation(X_raw)
    ids_all = list(interest.index)
    robust = [c for c in ids_all
              if not np.isnan(interest.loc[c, 'persistence'])
              and interest.loc[c, 'persistence'] >= persistence_cut]
    heat_ids = (robust if (robust_only and len(robust) >= 2) else ids_all)
    heat_ids = sorted(heat_ids, key=lambda c: -interest.loc[c, 'score'])

    reg = _NameRegistry()

    fig_all, lab_all = marker_heatmap(
        stats, interest, top_k=heatmap_top_k, cluster_order=sorted(ids_all),
        corr=corr, max_r=max_r,
        title=f'What separates each cluster &mdash; {_html.escape(dataset_name)}',
        subtitle=f'top {heatmap_top_k} features per cluster &nbsp;|&nbsp; {params_line}')
    fig_rb, lab_rb = marker_heatmap(
        stats, interest, top_k=heatmap_top_k, cluster_order=heat_ids,
        corr=corr, max_r=max_r,
        title=f'What separates each cluster &mdash; {_html.escape(dataset_name)}',
        subtitle=(f'top {heatmap_top_k} features per cluster &nbsp;|&nbsp; '
                  f'stable clusters only (persistence ≥ {persistence_cut}) '
                  f'&nbsp;|&nbsp; {params_line}'))
    id_all, id_rb = reg.add('hmA', lab_all), reg.add('hmR', lab_rb)

    expand = set(interest.head(n_expand).index)
    cards = []
    for cid in ids_all:
        info = interest.loc[cid]
        pers = '—' if np.isnan(info.persistence) else f'{info.persistence:.2f}'
        pill = ('<span class="pill ok">well-tested</span>' if info.testable
                else '<span class="pill warn">&#9888; too few cells per well to test</span>')
        # quick trust check, same rule as the per-well QC table at the bottom
        _wtip = (f'{info.eff_wells:.1f} effective wells; the largest single well holds '
                 f'{info.max_well_share:.0%} of this cluster')
        pill += (f'<span class="pill bad" title="{_wtip}">&#9888; mostly from one or two wells</span>'
                 if info.concentrated else
                 f'<span class="pill ok" title="{_wtip}">seen across many wells</span>')
        fb, lb = marker_bars(stats, cid, corr=corr, max_r=max_r)
        bars = _fig(fb, div_id=reg.add('bar', lb))

        fd, ld = marker_distributions(X_raw, clusters, stats, cid, feature_cols,
                                      corr=corr, max_r=max_r)
        dist = _fig(fd, div_id=reg.add('dst', ld))

        invo = _fig(involvement(stats, cid))
        thumb = _fig(umap_thumb(embedding, clusters, cid,
                                color=colors.get(cid, '#c0392b')))
        note_line = ''
        if cluster_notes is not None and cid in getattr(cluster_notes, 'index', []):
            note_line = f'<div class="meta" style="margin-top:8px">{cluster_notes.loc[cid]}</div>'
        cards.append(f"""
<details class="card" id="c{cid}" {'open' if cid in expand else ''}>
  <summary>
    <span class="swatch" style="background:{colors.get(cid, '#888')}"></span>
    <span class="ctitle">Cluster {cid}</span>
    <span class="meta">{int(info.n_cells):,} cells &nbsp;&middot;&nbsp;
      {int(info.n_wells)} wells ({info.eff_wells:.1f} effective) &nbsp;&middot;&nbsp;
      stability {pers} &nbsp;&middot;&nbsp;
      {info.top_share:.0%} {_html.escape(str(info.top_group))}
      ({info.top_fold:.1f}&times;)</span>{pill}
  </summary>
  <div class="body">
    <div class="summ">{cluster_sentence(stats, cid, info, corr=corr)}</div>{note_line}
    <div class="row">
      <div><div class="lbl">Features that set this cluster apart</div>{bars}</div>
      <div>
        <div class="lbl">Where in the cell the differences are</div>{invo}
        <div class="lbl" style="margin-top:12px">Where this cluster sits on the map</div>{thumb}
      </div>
    </div>
    <div class="lbl">Are the cells all alike? (distribution of the strongest features)</div>
    {dist}
  </div>
</details>""")

    # Callers pass None for a section they could not build (a figure that does not
    # exist in the kernel, say), so drop those rather than making every caller filter.
    extra_sections = [e for e in (extra_sections or ()) if e]
    extra = ''.join(
        f'<section><h2>{_html.escape(t)}</h2><div class="sub">{_html.escape(s)}</div>{h}</section>'
        for t, s, h in extra_sections)
    # The built-in sections come after whatever the caller supplied, so their numbers
    # depend on how many of those there were.
    _n0 = len(extra_sections)
    sec_heat, sec_cards, sec_pairs = _n0 + 1, _n0 + 2, _n0 + 3

    # ---- section 4: compare two clusters directly -----------------------
    pair_data = pair_panel_payload(pairs, corr=corr, max_r=max_r, k=pair_top_k)
    pair_section = ''
    if pair_data:
        pair_ids = sorted({int(p) for key in pair_data for p in key.split('|')})
        def _opt(c, sel):
            r = interest.loc[c]
            return (f'<option value="{c}"{" selected" if c == sel else ""}>'
                    f'Cluster {c} &mdash; {int(r.n_cells):,} cells, '
                    f'{_html.escape(str(r.top_group))}</option>')
        first, second = pair_ids[0], pair_ids[1]
        pair_section = f"""
<section>
  <h2>{sec_pairs} &middot; Compare two clusters</h2>
  <div class="sub">How two clusters differ from <b>each other</b>, rather than from
    everything else.</div>
  <div class="read">
  <b>Why this is a different question.</b> Everything above compares a cluster with the
  whole population. Two clusters that are both, say, LatA-enriched will therefore come
  back with much the same marker list, even though they sit in different places on the
  map. Comparing them head to head uses only the cells in those two clusters, so what
  you see is what actually separates them.
  <br><br>
  Bars to the <b>right</b> are higher in the cluster on the left of the pair; to the
  <b>left</b>, higher in the other. <b>&#9679;</b> means it passed the same well-level
  test used everywhere else here.
  <br><br>
  <b>This is not a question about abundance.</b> It compares what cells look like, not
  how many there are. &ldquo;Is this cluster commoner under LatA?&rdquo; is a different
  test entirely.
  </div>
  <div style="margin:10px 0 14px;font-size:13px">
    <select id="pairA">{''.join(_opt(c, first) for c in pair_ids)}</select>
    &nbsp;versus&nbsp;
    <select id="pairB">{''.join(_opt(c, second) for c in pair_ids)}</select>
    <span id="pairInfo" class="hint" style="margin-left:12px;color:#777"></span>
  </div>
  <div id="pairPlot" style="min-height:420px"></div>
</section>"""

    # ---- caller-supplied sections at the bottom (e.g. per-well QC) --------
    _nt = sec_pairs if pair_section else sec_cards
    trailing = ''.join(
        f'<section><h2>{_nt + i} &middot; {_html.escape(t)}</h2>'
        f'<div class="sub">{_html.escape(s)}</div>{h}</section>'
        for i, (t, s, h) in enumerate([e for e in (trailing_sections or ()) if e], 1))

    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Cluster fingerprints — {_html.escape(dataset_name)}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{_CSS}
</head><body><div class="wrap">
<h1>Cluster fingerprints &mdash; {_html.escape(dataset_name)}</h1>
<div class="sub">{_html.escape(params_line)}</div>

<div class="namebar">
  <strong>Feature names:</strong>
  <label><input type="radio" name="nm" value="plain" checked> Plain English</label>
  <label><input type="radio" name="nm" value="technical"> Technical</label>
  <label><input type="radio" name="nm" value="both"> Both</label>
  <span style="border-left:1px solid #ddd;padding-left:15px">
    <strong>Find a feature:</strong>
    <input type="search" id="fsearch" placeholder="e.g. striation, ring, CytoC"
           style="padding:3px 8px;font-size:13px;width:210px">
    <button class="tog" id="fclear" type="button">clear</button>
    <span id="fcount" class="hint" style="margin-left:8px"></span>
  </span>
  <span class="hint">Plain reads well on a slide or poster; technical is the exact
    measurement name, matching the CSV column and the instrument documentation.
    Hovering always shows both. Searching filters the features already on the page
    (the top markers per cluster) and never re-runs any statistics; the counter
    also reports how many features match across the whole panel, so a search that
    shows nothing tells you whether the feature is absent or simply not a top marker.</span>
</div>

{extra}

<section>
  <h2>{sec_heat} &middot; What separates the clusters</h2>
  <div class="sub">The overview: each cluster's strongest distinguishing features.</div>
  {_HOWTO_HEAT}
  <label style="font-size:13px"><input type="checkbox" id="showall"> Show all
    {len(ids_all)} clusters (default shows the {len(heat_ids)} most stable)</label>
  <div id="hm_rb">{_fig(fig_rb, div_id=id_rb)}</div>
  <div id="hm_all" style="display:none">{_fig(fig_all, div_id=id_all)}</div>
</section>

<section>
  <h2>{sec_cards} &middot; Cluster by cluster</h2>
  <div class="sub">Ordered by how much each cluster merits a closer look &mdash;
    stability, how lopsided its treatment make-up is, and how many wells it spans.
    Cluster size is deliberately not part of that score, so a small, tight,
    treatment-specific cluster ranks above a large undifferentiated one.
    The top {n_expand} are open; the rest are one click away.</div>
  {_HOWTO_CARD}
  {''.join(cards)}
</section>

{pair_section}

{trailing}

{methods_block(stats, interest, control=control)}
</div>
<script>
var FIGS = {reg.as_json()};
var ALL_FEATURES = {_NameRegistry.all_features_json(stats)};
var PAIRS = {_json.dumps(pair_data)};
var MODE = 'plain', QUERY = '';

// ---- section 4: two clusters head to head --------------------------------
// Only one direction of each pair is stored; asking for the reverse flips the
// sign and the colours rather than holding a second copy.
function drawPair() {{
  if (!Object.keys(PAIRS).length) return;
  var a = document.getElementById('pairA').value,
      b = document.getElementById('pairB').value,
      info = document.getElementById('pairInfo');
  if (a === b) {{
    Plotly.purge('pairPlot');
    info.textContent = 'Pick two different clusters.';
    return;
  }}
  var key = a + '|' + b, flip = false;
  if (!PAIRS[key]) {{ key = b + '|' + a; flip = true; }}
  if (!PAIRS[key]) {{
    Plotly.purge('pairPlot');
    info.textContent = 'That pair was not computed — see pair_top_n in Cell 6.';
    return;
  }}
  var p = PAIRS[key],
      sign = flip ? -1 : 1,
      nA = flip ? p.n_b : p.n_a,
      nB = flip ? p.n_a : p.n_b,
      vals = p.values.map(function(v) {{ return sign * v; }}),
      labs = p[MODE],
      keep = [];
  for (var i = 0; i < labs.length; i++) {{
    var hay = (p.plain[i] + ' ' + p.technical[i]).toLowerCase();
    if (!QUERY || hay.indexOf(QUERY) !== -1) keep.push(i);
  }}
  var hover = keep.map(function(i) {{
    var au = flip ? (1 - p.auroc[i]) : p.auroc[i];
    var q = p.q[i] === null ? 'not testable'
          : (p.q[i] < 0.05 ? 'q=' + p.q[i].toExponential(1)
                           : 'q=' + p.q[i].toFixed(2) + ' (n.s.)');
    return '<b>' + p.plain[i] + '</b><br><i>' + p.technical[i] + '</i><br><br>'
         + 'AUROC ' + au.toFixed(2) + ' — a Cluster ' + a + ' cell scores higher than a '
         + 'Cluster ' + b + ' cell ' + Math.round(au * 100) + '% of the time<br>' + q;
  }});
  Plotly.react('pairPlot', [{{
    type: 'bar', orientation: 'h',
    x: keep.map(function(i) {{ return vals[i]; }}),
    y: keep.map(function(i) {{ return 'p' + i; }}),
    marker: {{color: keep.map(function(i) {{
      return vals[i] >= 0 ? '{UP_C}' : '{DN_C}'; }})}},
    customdata: hover, hovertemplate: '%{{customdata}}<extra></extra>'
  }}], {{
    width: 900, height: Math.max(340, 26 * keep.length + 110),
    margin: {{l: 10, r: 20, t: 10, b: 54}},
    paper_bgcolor: 'white', plot_bgcolor: 'white', bargap: 0.25,
    xaxis: {{title: 'higher in Cluster ' + b + '  ←    →  higher in Cluster ' + a,
             range: [-0.5, 0.5], zeroline: true, zerolinecolor: '#888',
             tickvals: [-0.5, -0.25, 0, 0.25, 0.5],
             ticktext: ['much lower', 'lower', 'same', 'higher', 'much higher']}},
    yaxis: {{automargin: true, tickfont: {{size: 10}}, tickmode: 'array',
             tickvals: keep.map(function(i) {{ return 'p' + i; }}),
             ticktext: keep.map(function(i) {{ return labs[i]; }})}}
  }}, {{displaylogo: false}});
  info.textContent = 'Cluster ' + a + ': ' + nA.toLocaleString() + ' cells  ·  '
                   + 'Cluster ' + b + ': ' + nB.toLocaleString() + ' cells  ·  '
                   + p.wells + ' wells had enough cells on both sides to test';
}}

// Stash each figure's original arrays once, so filtering is always applied to the
// full data rather than to whatever the previous search left behind.
function orig(gd, m) {{
  if (!gd._orig) {{
    var d = gd.data;
    gd._orig = (m.kind === 'heatmap')
      ? {{z: d[0].z.map(function(r) {{ return r.slice(); }}),
          cd: d[0].customdata.map(function(r) {{ return r.slice(); }}),
          dotx: d[1] ? d[1].x.slice() : [], doty: d[1] ? d[1].y.slice() : []}}
      : {{x: d[0].x.slice(), cd: (d[0].customdata || []).slice(),
          col: (d[0].marker.color || []).slice()}};
  }}
  return gd._orig;
}}

function refresh() {{
  Object.keys(FIGS).forEach(function(id) {{
    var m = FIGS[id], gd = document.getElementById(id);
    if (!gd || !gd.layout) return;

    if (m.kind === 'anno') {{           // distribution panel titles: names only
      var upd = {{}};
      m.labels[MODE].forEach(function(t, i) {{ upd['annotations[' + i + '].text'] = t; }});
      Plotly.relayout(gd, upd);
      return;
    }}

    var keep = [];
    for (var i = 0; i < m.search.length; i++) {{
      if (!QUERY || m.search[i].indexOf(QUERY) !== -1) keep.push(i);
    }}
    var o = orig(gd, m);
    var keys = keep.map(function(i) {{ return m.keys[i]; }});
    var text = keep.map(function(i) {{ return m.labels[MODE][i]; }});

    if (m.kind === 'heatmap') {{
      var kept = {{}};
      keys.forEach(function(k) {{ kept[k] = 1; }});
      var dx = [], dy = [];
      for (var j = 0; j < o.doty.length; j++) {{
        if (kept[o.doty[j]]) {{ dx.push(o.dotx[j]); dy.push(o.doty[j]); }}
      }}
      Plotly.restyle(gd, {{
        y: [keys],
        z: [keep.map(function(i) {{ return o.z[i]; }})],
        customdata: [keep.map(function(i) {{ return o.cd[i]; }})]
      }}, [0]);
      if (gd.data[1]) Plotly.restyle(gd, {{x: [dx], y: [dy]}}, [1]);
    }} else {{
      Plotly.restyle(gd, {{
        y: [keys],
        x: [keep.map(function(i) {{ return o.x[i]; }})],
        customdata: [keep.map(function(i) {{ return o.cd[i]; }})],
        'marker.color': [keep.map(function(i) {{ return o.col[i]; }})]
      }}, [0]);
    }}
    Plotly.relayout(gd, {{'yaxis.tickvals': keys, 'yaxis.ticktext': text}});
  }});

  drawPair();   // the pair panel follows the same name mode and search filter

  var c = document.getElementById('fcount');
  if (!QUERY) {{ c.textContent = ''; return; }}
  var shown = 0;
  Object.keys(FIGS).forEach(function(k) {{
    var m = FIGS[k];
    if (!m.search) return;
    m.search.forEach(function(s) {{ if (s.indexOf(QUERY) !== -1) shown++; }});
  }});
  var total = ALL_FEATURES.filter(function(s) {{ return s.indexOf(QUERY) !== -1; }}).length;
  if (!total) {{
    c.textContent = 'no feature in this panel matches';
  }} else if (!shown) {{
    c.textContent = total + ' feature(s) match, but none are among the top markers '
                  + 'shown here — nothing was hidden by the search';
  }} else {{
    c.textContent = shown + ' shown · ' + total + ' in the full panel';
  }}
}}

document.querySelectorAll('input[name=nm]').forEach(function(r) {{
  r.addEventListener('change', function(e) {{
    if (e.target.checked) {{ MODE = e.target.value; refresh(); }}
  }});
}});
document.getElementById('fsearch').addEventListener('input', function(e) {{
  QUERY = e.target.value.trim().toLowerCase(); refresh();
}});
document.getElementById('fclear').addEventListener('click', function() {{
  document.getElementById('fsearch').value = ''; QUERY = ''; refresh();
}});
['pairA', 'pairB'].forEach(function(id) {{
  var el = document.getElementById(id);
  if (el) el.addEventListener('change', drawPair);
}});
drawPair();
document.getElementById('showall').addEventListener('change', function(e) {{
  document.getElementById('hm_all').style.display = e.target.checked ? '' : 'none';
  document.getElementById('hm_rb').style.display  = e.target.checked ? 'none' : '';
  window.dispatchEvent(new Event('resize'));
}});
document.querySelectorAll('.js-plotly-plot').forEach(function(gd) {{
  gd.on && gd.on('plotly_click', function(ev) {{
    var p = ev.points && ev.points[0]; if (!p || !p.x) return;
    var m = String(p.x).match(/^C(\\d+)/); if (!m) return;
    var card = document.getElementById('c' + m[1]);
    if (card) {{ card.open = true; card.scrollIntoView({{behavior:'smooth', block:'start'}}); }}
  }});
}});
</script>
</body></html>"""
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(doc)
    return path


# =====================================================================
#  5. COMPARING TWO CLUSTERS DIRECTLY
# =====================================================================
# Everything above asks "how does this cluster differ from everything else?".
# That is the right opening question, but it hides the one you often want next:
# two clusters can both be LatA-enriched and sit far apart on the map, and
# one-vs-rest will hand you nearly the same marker list for both. Comparing them
# to each other instead of to the background is what separates them.
#
# NOTE this is not a test of abundance. Whether a patch of morphology space is
# more CROWDED under a treatment contrasts treatments and counts cells; this
# contrasts two morphology regions and measures features. Neither substitutes
# for the other, and a question about abundance ("is cluster 3 commoner under
# LatA?") needs a well-level abundance test, not this.

def pair_marker_stats(X, clusters, wells, feature_names, cid_a, cid_b,
                      channel_map=None, **kw):
    """Markers separating cluster `cid_a` from cluster `cid_b`, ignoring all other cells.

    Same statistics as `cluster_marker_stats` -- AUROC for effect size, a paired
    t-test across wells for significance -- but the comparison group is cluster B
    rather than the whole population. Positive effect = higher in A.
    """
    clusters = np.asarray(clusters)
    keep = np.isin(clusters, [cid_a, cid_b])
    if not keep.any():
        return None
    # inside the subset: A becomes the cluster, B becomes "the rest"
    relabelled = np.where(clusters[keep] == cid_a, 0, -1)
    out = cluster_marker_stats(np.asarray(X)[keep], relabelled,
                               np.asarray(wells)[keep], feature_names,
                               channel_map=channel_map, **kw)
    if out is None or not len(out):
        return None
    out = out[out.cluster == 0].copy()
    out['cluster_a'], out['cluster_b'] = cid_a, cid_b
    out['n_cells_a'] = int((clusters == cid_a).sum())
    out['n_cells_b'] = int((clusters == cid_b).sum())
    return out


def compare_pairs(X, clusters, wells, feature_names, cluster_ids,
                  channel_map=None, **kw):
    """Run `pair_marker_stats` over every pair drawn from `cluster_ids`.

    Returns {(a, b): stats}. Only one direction per pair is stored -- (b, a) is
    the same comparison with the sign flipped, and the report handles that.
    """
    ids = sorted(int(c) for c in cluster_ids)
    out = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            s = pair_marker_stats(X, clusters, wells, feature_names, a, b,
                                  channel_map=channel_map, **kw)
            if s is not None:
                out[(a, b)] = s
    return out


# =====================================================================
#  6. FINGERPRINTING AN ARBITRARY GROUP OF CELLS
# =====================================================================

def group_marker_stats(X, group_mask, wells, feature_names, channel_map=None, **kw):
    """Fingerprint any set of cells against all the others.

    The group does not have to be an HDBSCAN cluster. Any selection of cells
    works -- for example the cells in a region of the map that a separate
    abundance analysis flagged as shifted under treatment. Pass them as
    `group_mask` and you get a fingerprint of those cells, with the same
    well-level statistics as everything else here.

    An abundance analysis says WHERE the map shifted; it only counts cells and
    cannot say what those cells look like. This answers that second question.

    Returns a one-'cluster' stats frame (cluster == 0 is the group).
    """
    mask = np.asarray(group_mask).astype(bool)
    return cluster_marker_stats(X, np.where(mask, 0, -1), wells, feature_names,
                                channel_map=channel_map, **kw)


# =====================================================================
#  7. PAIR-COMPARISON PANEL FOR THE REPORT
# =====================================================================

def pair_panel_payload(pairs, corr=None, max_r=0.8, k=8):
    """Pack the pairwise comparisons into something the page can switch between.

    One figure is drawn and its contents swapped in the browser, rather than
    embedding a separate plot per pair -- with a handful of clusters the pair
    count grows quickly and a plot each would bloat the file for no benefit.
    Only one direction per pair is stored; picking the reverse flips the sign.
    """
    payload = {}
    for (a, b), s in (pairs or {}).items():
        d = s.copy()
        d['cluster'] = 0
        up, dn = top_markers(d, 0, k=k, corr=corr, max_r=max_r)
        rows = pd.concat([dn.iloc[::-1], up.iloc[::-1]])
        if not len(rows):
            continue
        entry = dict(plain=[], technical=[], both=[], values=[], q=[], status=[],
                     auroc=[], n_a=int(s.n_cells_a.iloc[0]), n_b=int(s.n_cells_b.iloc[0]),
                     wells=int(s.n_wells_used.iloc[0]))
        for _, r in rows.iterrows():
            mark = ('\u25cf ' if r.status == 'significant'
                    else '\u26a0 ' if r.status == 'underpowered' else '')
            tech = str(getattr(r, 'feature_tech', r.feature))
            entry['plain'].append(mark + str(r.feature))
            entry['technical'].append(mark + tech)
            entry['both'].append(f'{mark}{r.feature}<br>'
                                 f'<span style="font-size:9px;color:#8a8f96">{tech}</span>')
            entry['values'].append(round(float(r.effect), 4))
            entry['auroc'].append(round(float(r.auroc), 3))
            entry['q'].append(None if pd.isna(r.q_value) else float(r.q_value))
            entry['status'].append(str(r.status))
        payload[f'{a}|{b}'] = entry
    return payload


# =====================================================================
#  8. STATIC EXPORT FOR SLIDES AND POSTERS
# =====================================================================
# The interactive report is for working; this is for showing. Same numbers,
# stripped of anything that only makes sense with a mouse: no hover, no search,
# no toggles, no "how to read" boxes. Bigger type, fewer clusters, one figure
# per printed page.
#
# Deliberately has no extra dependencies -- it writes HTML you can screenshot or
# print to PDF (vector, so it holds up at poster size). If `kaleido` happens to
# be installed it will also drop PNG/SVG files next to it, but nothing here
# requires that.

_STATIC_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;padding:26px;
     background:#fff;color:#111}
h1{font-size:25px;margin:0 0 5px}
h2{font-size:20px;margin:30px 0 7px;padding-top:6px}
.sub{color:#555;font-size:14px;margin-bottom:6px}
.note{color:#666;font-size:13px;margin:5px 0 16px;line-height:1.55}
.block{page-break-inside:avoid;margin-bottom:26px}
@media print{
  body{padding:0}
  h2{page-break-before:always}
  h2:first-of-type{page-break-before:avoid}
}
"""


def _enlarge(fig, scale=1.35):
    """Bump every font in a figure. Slide and poster type has to survive being
    read from across a room, and the interactive defaults do not."""
    fig = go.Figure(fig)
    lay = fig.layout
    base = (lay.font.size or 12)
    fig.update_layout(font=dict(size=round(base * scale)))
    for ax in ('xaxis', 'yaxis'):
        a = getattr(lay, ax, None)
        if a is not None:
            size = (a.tickfont.size or 11) * scale
            fig.update_layout(**{ax: dict(tickfont=dict(size=round(size)))})
    for anno in fig.layout.annotations or ():
        anno.font.size = round((anno.font.size or 11) * scale)
    return fig


def export_static(path, stats, interest, X_raw, clusters, feature_cols, colors,
                  dataset_name='', params_line='', cluster_ids=None,
                  top_k_heatmap=3, top_k_card=6, corr=None, max_r=0.8,
                  name_mode='plain', scale=1.35, also_images=False):
    """Write a presentation-ready page: overview heatmap + one bar chart per cluster.

    cluster_ids : which clusters to show; default is the six most interesting.
                  Keep it small -- a slide with twenty clusters reads as noise.
    name_mode   : 'plain' for a talk, 'technical' if the audience wants exact
                  measurement names, 'both' to hedge.
    also_images : additionally write PNG/SVG per figure, if kaleido is installed.
    """
    if corr is None:
        corr = feature_correlation(X_raw)
    ids = list(cluster_ids) if cluster_ids is not None else list(interest.index[:6])
    ids = [c for c in ids if c in interest.index]
    if not ids:
        raise ValueError("no clusters to export")

    blocks, figures = [], []

    fig_hm, lab_hm = marker_heatmap(
        stats, interest, top_k=top_k_heatmap, cluster_order=ids, corr=corr, max_r=max_r,
        title=f'What separates each cluster \u2014 {_html.escape(dataset_name)}',
        subtitle=params_line)
    fig_hm.update_layout(yaxis=dict(ticktext=lab_hm['labels'][name_mode]))
    fig_hm = _enlarge(fig_hm, scale)
    figures.append(('overview_heatmap', fig_hm))
    blocks.append(
        '<div class="block"><h2>What separates the clusters</h2>'
        '<div class="note">Colour is how far a cluster sits from all other cells on that '
        'feature (red higher, blue lower). A dot marks a difference that passed a '
        'well-level test. Each cluster gets the same number of rows, so none is '
        'crowded out.</div>'
        + fig_hm.to_html(full_html=False, include_plotlyjs=False,
                         config={'staticPlot': True}) + '</div>')

    for cid in ids:
        r = interest.loc[cid]
        fig_b, lab_b = marker_bars(stats, cid, k=top_k_card, corr=corr, max_r=max_r)
        fig_b.update_layout(yaxis=dict(ticktext=lab_b['labels'][name_mode]),
                            width=880)
        fig_b = _enlarge(fig_b, scale)
        figures.append((f'cluster_{cid}', fig_b))
        power = ('' if r.testable else
                 ' <b>Not testable</b> \u2014 too few cells per well; effect sizes only.')
        blocks.append(
            f'<div class="block"><h2>Cluster {cid}</h2>'
            f'<div class="sub">{int(r.n_cells):,} cells &middot; {int(r.n_wells)} wells '
            f'&middot; {r.top_share:.0%} {_html.escape(str(r.top_group))} '
            f'({r.top_fold:.1f}&times; more than expected)</div>'
            f'<div class="note">Bars show how cleanly this cluster separates from all '
            f'other cells on each feature. &#9679; passed well-level testing.{power}</div>'
            + fig_b.to_html(full_html=False, include_plotlyjs=False,
                            config={'staticPlot': True}) + '</div>')

    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>{_html.escape(dataset_name)} \u2014 figures</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{_STATIC_CSS}</style></head><body>
<h1>{_html.escape(dataset_name)}</h1>
<div class="sub">{_html.escape(params_line)}</div>
<div class="note">Print to PDF for vector figures at poster size, or screenshot a
panel for a slide. Numbers are identical to the interactive report.</div>
{''.join(blocks)}
</body></html>"""
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(doc)

    written = [path]
    if also_images:
        out_dir = os.path.dirname(os.path.abspath(path))
        for name, fig in figures:
            for ext in ('png', 'svg'):
                try:
                    p = os.path.join(out_dir, f'{name}.{ext}')
                    fig.write_image(p, scale=2 if ext == 'png' else None)
                    written.append(p)
                except Exception as exc:          # kaleido missing or failed
                    print(f"  [images skipped] {type(exc).__name__}: install kaleido "
                          f"(pip install kaleido) to write {ext.upper()} directly")
                    also_images = False
                    break
            if not also_images:
                break
    return written
