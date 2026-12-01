"""
Sweep enrichment grid — how each setting splits every condition across clusters.

Reads the data a UMAP Engine Cell 2b sweep saves in its folder
(nn_sweep_cells.csv.gz + nn_sweep_meta.json) and draws, for every
N_NEIGHBORS x min-cluster-size setting, the report's "Group Enrichment" chart:
one horizontal stacked bar per condition = % of that condition's cells in each
cluster (grey = unassigned: in no cluster; HDBSCAN calls these 'noise').  Same layout as the sweep picture: rows = N_NEIGHBORS,
columns = cluster size.  Nothing is recomputed — it takes seconds.

Two outputs in the same folder:
  nn_sweep_enrichment.html  interactive: hover a segment for setting, cluster, condition, %
  nn_sweep_enrichment.png   static (slides): cluster numbers printed on segments >= 6% wide

Colours: the report's cluster palette (Cell 5), shared with the sweep picture —
cluster k has the same colour on the sweep map and in these bars for the SAME
setting.  Across settings, cluster numbers mean different groups of cells.

This view uses the treatment labels, so it is for EVALUATING how the settings
change the enrichment profiles — not for picking settings (pick from the
outcome-blind sweep picture first).

Usage (work env Python). Cell 2b runs this automatically; to run it by hand:
    python tools/sweep_enrichment.py  UMAP_Engine/plots/<dataset>/tuning/<date>_nn_select
    python tools/sweep_enrichment.py  <sweep folder>  --exclude=LV_,SV_     # leave conditions out
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px

NOISE = '#c8c8c8'
LABEL_MIN_PCT = 6.0      # PNG: print the cluster number on segments at least this wide


def _hex(s):
    s = str(s)
    if s.startswith('rgb('):
        return '#%02x%02x%02x' % tuple(int(float(v)) for v in s[4:-1].split(','))
    return s


# Cell 5's cluster palette (also used by Cell 2b): 45 colours before any repeat
PALETTE = [_hex(c) for c in (['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#f39c12',
                              '#1abc9c', '#e67e22', '#34495e', '#e91e63', '#00bcd4']
                             + px.colors.qualitative.Bold + px.colors.qualitative.Dark24)]


def _text_colour(hex_colour):
    h = hex_colour.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 'black' if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else 'white'


def _tables(cells, groups, nns, sizes):
    """{(nn, size): crosstab % (rows = groups, cols = cluster ids incl. -1)}"""
    out = {}
    for nn in nns:
        for m in sizes:
            lab = cells[f'nn{nn}_mcs{m}']
            out[(nn, m)] = (pd.crosstab(cells.Label, lab, normalize='index').reindex(groups).fillna(0) * 100,
                            100 * (lab == -1).mean())
    return out


def _png(tabs, groups, nns, sizes, meta, path):
    import matplotlib.pyplot as plt     # backend: Agg from the command line; the notebook's own inside Jupyter
    n_g = len(groups)
    fig, axes = plt.subplots(len(nns), len(sizes),
                             figsize=(6.6 * len(sizes) + 0.6, 0.24 * n_g * len(nns) + 1.2 * len(nns)),
                             squeeze=False, sharey=True, layout='constrained')
    ypos = np.arange(n_g)[::-1]                       # first condition at the top
    for r, nn in enumerate(nns):
        for c, m in enumerate(sizes):
            ax = axes[r][c]
            ct, noise = tabs[(nn, m)]
            clusters = sorted(k for k in ct.columns if k >= 0)
            left = np.zeros(n_g)
            for k in clusters + ([-1] if -1 in ct.columns else []):
                col = NOISE if k == -1 else PALETTE[clusters.index(k) % len(PALETTE)]
                w = ct[k].to_numpy()
                ax.barh(ypos, w, left=left, color=col, height=0.82, linewidth=0)
                if k >= 0:
                    for y, l0, wi in zip(ypos, left, w):
                        if wi >= LABEL_MIN_PCT:
                            ax.text(l0 + wi / 2, y, str(k), ha='center', va='center',
                                    fontsize=6, color=_text_colour(col))
                left += w
            ax.set_title(f'nn {nn} · size {m}\n{len(clusters)} clusters · {noise:.0f}% unassigned', fontsize=10)
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 50, 100])
            ax.tick_params(axis='x', labelsize=8)
            ax.set_yticks(ypos)
            ax.set_yticklabels(groups, fontsize=8)
            ax.tick_params(axis='y', labelleft=True)      # condition names on every panel
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            if r == len(nns) - 1:
                ax.set_xlabel("% of the condition's cells", fontsize=9)
    fig.suptitle(f"Where each condition's cells go — {meta['input_file']}\n"
                 'rows = N_NEIGHBORS · columns = min cluster size · bar = one condition, split by cluster '
                 '(numbers = cluster, grey = unassigned)\ncolours match the sweep map for the same setting · '
                 'treatment-aware view — for evaluating settings, not for picking them', fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _html(tabs, groups, nns, sizes, meta, path):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    titles = [f'nn {nn} · size {m} — {len([k for k in tabs[(nn, m)][0].columns if k >= 0])} clusters · '
              f'{tabs[(nn, m)][1]:.0f}% unassigned' for nn in nns for m in sizes]
    fig = make_subplots(rows=len(nns), cols=len(sizes), shared_yaxes=True, subplot_titles=titles,
                        horizontal_spacing=0.09, vertical_spacing=min(0.05, 0.4 / max(len(nns) - 1, 1)))
    for r, nn in enumerate(nns, 1):
        for c, m in enumerate(sizes, 1):
            ct, _ = tabs[(nn, m)]
            clusters = sorted(k for k in ct.columns if k >= 0)
            for k in clusters + ([-1] if -1 in ct.columns else []):
                col = NOISE if k == -1 else PALETTE[clusters.index(k) % len(PALETTE)]
                name = 'Unassigned' if k == -1 else f'Cluster {k}'
                fig.add_trace(go.Bar(
                    x=ct[k].to_numpy(), y=groups, orientation='h', marker_color=col, name=name,
                    showlegend=False,
                    hovertemplate=f'<b>nn {nn} · size {m}</b><br>{name}<br>%{{y}}: %{{x:.1f}}% of its cells'
                                  '<extra></extra>'), row=r, col=c)
    fig.update_layout(
        barmode='stack', plot_bgcolor='white', paper_bgcolor='white',
        width=600 * len(sizes) + 120, height=(18 * len(groups) + 90) * len(nns) + 140,
        title=dict(text=(f"Where each condition's cells go — {meta['input_file']}<br>"
                         '<sup>rows = N_NEIGHBORS · columns = min cluster size · hover a segment for its cluster · '
                         'colours match the sweep map for the same setting · treatment-aware view — for '
                         'evaluating settings, not for picking them</sup>')),
        margin=dict(l=160, r=30, t=110, b=40))
    fig.update_yaxes(categoryorder='array', categoryarray=groups[::-1], tickfont=dict(size=10),
                     showticklabels=True)      # condition names on every panel
    fig.update_xaxes(range=[0, 100], tickvals=[0, 50, 100], tickfont=dict(size=9))
    for a in fig.layout.annotations:
        a.font.size = 11
    fig.write_html(path, include_plotlyjs=True, config={'displaylogo': False})


def main(argv):
    if not argv or argv[0].startswith('--'):
        sys.exit(__doc__)
    folder = argv[0]
    excl = next((a.split('=', 1)[1].split(',') for a in argv[1:] if a.startswith('--exclude=')), [])
    meta_p, cells_p = (os.path.join(folder, f) for f in ('nn_sweep_meta.json', 'nn_sweep_cells.csv.gz'))
    if not (os.path.exists(meta_p) and os.path.exists(cells_p)):
        sys.exit(f'No saved sweep data in {folder} — re-run Cell 2b (sweeps from 2026-11-16 on save it).')
    meta = json.load(open(meta_p, encoding='utf-8'))
    cells = pd.read_csv(cells_p)
    groups = [g for g in meta['group_order'] if not any(k.lower() in g.lower() for k in excl)]
    cells = cells[cells.Label.isin(groups)]
    nns, sizes = meta['n_neighbors'], meta['min_cluster_sizes']
    tabs = _tables(cells, groups, nns, sizes)
    png, html = (os.path.join(folder, f'nn_sweep_enrichment.{e}') for e in ('png', 'html'))
    _png(tabs, groups, nns, sizes, meta, png)
    _html(tabs, groups, nns, sizes, meta, html)
    print(f'Saved: {os.path.abspath(html)}\nSaved: {os.path.abspath(png)}')


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    main(sys.argv[1:])
