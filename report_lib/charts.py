"""Reusable OECD-styled chart builders (CRS=blue, IATI=teal everywhere).

Each builder returns ``(fig, ax)``; the caller adds ``theme.titled`` /
``theme.footer`` and saves with ``theme.save_fig``.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from . import theme as T


def _col(colors, j):
    return colors[j % len(colors)]


def dumbbell(labels, crs_vals, iati_vals, *, xlabel="", figsize=(8, None)):
    """Horizontal CRS●——●IATI per label."""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(figsize[0], figsize[1] or max(2.2, 0.5 * n + 1)))
    y = np.arange(n)
    for yi, c, i in zip(y, crs_vals, iati_vals):
        ax.plot([c, i], [yi, yi], color=T.FAINT, lw=3, zorder=1, solid_capstyle="round")
    ax.scatter(crs_vals, y, color=T.CRS, s=70, zorder=3, label="CRS")
    ax.scatter(iati_vals, y, color=T.IATI, s=70, zorder=3, label="IATI")
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel(xlabel); ax.legend(loc="lower right")
    return fig, ax


def stacked_h(labels, parts, *, colors=None, xlabel="", pct=True, figsize=(8, None)):
    """Horizontal stacked bars. ``parts`` = {series_name: values aligned to labels}.

    ``xlabel`` defaults to empty: on a share chart the % axis + subtitle already
    convey the meaning, and an axis label would collide with the bottom legend.
    """
    n = len(labels); keys = list(parts)
    colors = colors or T.CATEGORICAL
    fig, ax = plt.subplots(figsize=(figsize[0], figsize[1] or max(2.2, 0.5 * n + 1)))
    left = np.zeros(n); y = np.arange(n)
    for j, k in enumerate(keys):
        vals = np.asarray(parts[k], float)
        ax.barh(y, vals, left=left, color=_col(colors, j), label=k, height=0.62)
        left += vals
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
    if xlabel:
        ax.set_xlabel(xlabel)
    if pct:
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.margins(y=0.02)
    ax.legend(ncol=min(len(keys), 4), loc="upper center", bbox_to_anchor=(0.5, -0.16))
    return fig, ax


def grouped_bar(categories, series, *, colors=None, ylabel="", pct=False, figsize=(8, 4)):
    keys = list(series); n = len(categories); k = len(keys)
    colors = colors or [T.CRS, T.IATI, T.ACCENT, T.GOOD]
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(n); w = 0.8 / k
    for j, key in enumerate(keys):
        ax.bar(x + (j - (k - 1) / 2) * w, series[key], w, color=_col(colors, j), label=key)
    ax.set_xticks(x); ax.set_xticklabels(categories); ax.set_ylabel(ylabel)
    if pct:
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend()
    return fig, ax


def lollipop(labels, values, *, color=T.CRS, xlabel="", sort=True, pct=True,
             highlight=None, figsize=(8, None)):
    """Horizontal lollipop. ``highlight`` = set of labels drawn in the accent colour."""
    fmt = "{:.0%}" if pct else "{:,.0f}"
    idx = np.argsort(values) if sort else np.arange(len(values))
    labels = [labels[i] for i in idx]; values = [values[i] for i in idx]
    n = len(labels)
    fig, ax = plt.subplots(figsize=(figsize[0], figsize[1] or max(2, 0.5 * n + 1)))
    y = np.arange(n)
    ax.hlines(y, 0, values, color=T.FAINT, lw=2)
    cols = [T.ACCENT if (highlight and lab in highlight) else color for lab in labels]
    ax.scatter(values, y, color=cols, s=80, zorder=3)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt.format(v), va="center", ha="left", fontsize=9, color=T.INK)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlabel(xlabel)
    if pct:
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    else:
        ax.xaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    ax.margins(x=0.18)
    if min(values) >= 0:
        ax.set_xlim(left=0)
    return fig, ax


def coverage_heatmap(row_labels, col_labels, matrix, *, cmap="Blues", fmt="{:.0%}",
                     figsize=None):
    """Completeness heatmap (values in [0,1]); annotates each cell."""
    M = np.asarray(matrix, float)
    fig, ax = plt.subplots(figsize=figsize or (1.1 * len(col_labels) + 3, 0.5 * len(row_labels) + 2))
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, fmt.format(v), ha="center", va="center",
                    color="white" if v > 0.55 else T.INK, fontsize=8)
    ax.set_xticks(np.arange(-.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
    ax.grid(which="major", visible=False)
    return fig, ax


def box_small_multiples(groups, *, ylabel="", logy=False, figsize=None):
    """One panel per key; within a panel, a box per series.
    ``groups`` = {panel_name: {series_name: values}}."""
    panels = list(groups); k = len(panels)
    fig, axes = plt.subplots(1, k, figsize=figsize or (3.0 * k, 3.6), sharey=True)
    if k == 1:
        axes = [axes]
    for ax, d in zip(axes, panels):
        series = groups[d]; names = list(series)
        data = [np.asarray(series[s], float) for s in names]
        data = [x[~np.isnan(x)] if x.size else x for x in data]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
        for patch, j in zip(bp["boxes"], range(len(names))):
            patch.set_facecolor(_col(T.CATEGORICAL, j)); patch.set_alpha(0.85)
            patch.set_edgecolor(T.GREY)
        for med in bp["medians"]:
            med.set_color(T.INK)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax.set_title(d, fontsize=11, color=T.INK)
        ax.grid(axis="x", visible=False)
        if logy:
            ax.set_yscale("log")
    axes[0].set_ylabel(ylabel)
    return fig, axes


def freshness(donors, iati_latest, crs_latest, *, figsize=(8, None)):
    """Per-donor latest available activity year: CRS vs IATI (IATI typically ahead)."""
    n = len(donors)
    fig, ax = plt.subplots(figsize=(figsize[0], figsize[1] or 0.6 * n + 1.5))
    y = np.arange(n)
    for yi, c, i in zip(y, crs_latest, iati_latest):
        ax.plot([c, i], [yi, yi], color=T.FAINT, lw=3, zorder=1)
        if i > c:
            ax.annotate(f"+{int(i - c)}y", ((c + i) / 2, yi), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8, color=T.ACCENT)
    ax.scatter(crs_latest, y, color=T.CRS, s=80, zorder=3, label="CRS latest year")
    ax.scatter(iati_latest, y, color=T.IATI, s=80, zorder=3, label="IATI latest year")
    ax.set_yticks(y); ax.set_yticklabels(donors); ax.invert_yaxis()
    ax.set_xlabel("latest activity year present"); ax.legend(loc="lower left")
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return fig, ax
