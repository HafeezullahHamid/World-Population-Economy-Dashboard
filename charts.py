"""
charts.py - every chart in the dashboard. Each function takes an already
filtered DataFrame and returns a Matplotlib figure, so a filter change
automatically updates all charts.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter, MaxNLocator

from filters import human, snapshot

PRIMARY = "#0F766E"
PALETTE = ["#0F766E", "#F59E0B", "#6366F1", "#EF4444", "#14B8A6", "#8B5CF6",
           "#84CC16", "#EC4899", "#0EA5E9", "#A16207"]

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlepad": 10,
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 100, "savefig.bbox": "tight",
})


def _format_axis(x, _):
    if abs(x) >= 1000 or x == 0:
        return human(x)
    return f"{x:g}"


fmt = FuncFormatter(_format_axis)


def build_color_maps(df, categorical_cols):
    """One fixed colour per category value, so colours never change when filtering."""
    return {c: {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(sorted(df[c].dropna().unique()))}
            for c in categorical_cols}


def _empty(msg="No data for the current filters"):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.text(0.5, 0.5, msg, ha="center", va="center", color="gray")
    ax.axis("off")
    return fig


def _robust(series, lo=1, hi=99):
    s = series.dropna()
    return (np.percentile(s, lo), np.percentile(s, hi)) if len(s) > 5 else (s.min(), s.max())


# ---- 1. PIE -----------------------------------------------------------------
def pie_chart(df, cols, cmap, cat, value):
    snap = snapshot(df, cols).dropna(subset=[value])
    data = snap.groupby(cat)[value].sum().sort_values(ascending=False)
    if data.empty or data.sum() <= 0:
        return _empty()
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.pie(data, labels=None, colors=[cmap[cat].get(k, "#999") for k in data.index],
           autopct=lambda p: f"{p:.1f}%" if p > 3 else "", startangle=90, pctdistance=0.78,
           wedgeprops={"width": 0.5, "edgecolor": "white"}, textprops={"fontsize": 10, "color": "white"})
    ax.legend(data.index, title=cat, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.set_title(f"Share of {value} by {cat}")
    return fig


# ---- 2. HISTOGRAM -------------------------------------------------------------
def histogram(df, cols, numeric, bins=30, log=False):
    s = snapshot(df, cols)[numeric].dropna()
    if log:
        s = s[s > 0]
    if s.empty:
        return _empty()
    lo, hi = _robust(s, 0, 99)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    sns.histplot(s[(s >= lo) & (s <= hi)], bins=bins, kde=True, color=PRIMARY, log_scale=log, ax=ax)
    ax.set_title(f"Distribution of {numeric}")
    ax.set_xlabel(numeric + (" (log scale)" if log else ""))
    ax.set_ylabel("Number of countries")
    if not log:
        ax.xaxis.set_major_formatter(fmt)
    return fig


# ---- 3. LINE ------------------------------------------------------------------
def line_chart(df, cols, cmap, numeric, top_n=5):
    d, idc = df.dropna(subset=[numeric]), cols["id"]
    if d.empty:
        return _empty()
    last = d.sort_values(cols["date"]).groupby(idc)[numeric].last().nlargest(top_n).index
    fig, ax = plt.subplots(figsize=(7, 4.4))
    sns.lineplot(data=d[d[idc].isin(last)], x=cols["date"], y=numeric, hue=idc,
                 hue_order=list(last), palette=PALETTE[:len(last)], linewidth=2, ax=ax)
    ax.set_title(f"{numeric} over time - top {top_n} countries")
    ax.set_xlabel(cols["date"])
    ax.yaxis.set_major_formatter(fmt)
    ax.legend(title=None, loc="upper left", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")
    return fig


# ---- 4. BAR -------------------------------------------------------------------
def bar_chart(df, cols, numeric, top_n=10, ascending=False):
    snap = snapshot(df, cols).dropna(subset=[numeric])
    if snap.empty:
        return _empty()
    top = snap.sort_values(numeric, ascending=ascending).head(top_n)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    sns.barplot(data=top, y=cols["id"], x=numeric, color=PRIMARY, ax=ax)
    for p, v in zip(ax.patches, top[numeric]):
        ax.text(p.get_width(), p.get_y() + p.get_height() / 2, " " + human(v), va="center", fontsize=9)
    ax.set_title(f"{'Lowest' if ascending else 'Top'} {len(top)} by {numeric}")
    ax.set_ylabel("")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(fmt)
    ax.margins(x=0.18)
    return fig


# ---- 5. SCATTER ---------------------------------------------------------------
def scatter(df, cols, cmap, x, y, hue, logx=False, logy=False):
    d = snapshot(df, cols).dropna(subset=[x, y])
    if logx:
        d = d[d[x] > 0]
    if logy:
        d = d[d[y] > 0]
    if d.empty:
        return _empty()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    sns.scatterplot(data=d, x=x, y=y, hue=hue, palette=cmap[hue], s=55, alpha=0.8,
                    edgecolor="white", ax=ax)
    if logx:
        ax.set_xscale("log")
    else:
        ax.xaxis.set_major_formatter(fmt)
    if logy:
        ax.set_yscale("log")
    else:
        ax.yaxis.set_major_formatter(fmt)
    ax.set_title(f"{y} vs {x}")
    ax.legend(title=hue, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    return fig


# ---- 6. BOX -------------------------------------------------------------------
def box_plot(df, cols, cmap, numeric, cat):
    d = df.dropna(subset=[numeric])
    if d.empty:
        return _empty()
    order = sorted(d[cat].unique())
    fig, ax = plt.subplots(figsize=(7, 4.4))
    sns.boxplot(data=d, x=cat, y=numeric, order=order, palette=cmap[cat], hue=cat, legend=False,
                fliersize=2, linewidth=1, ax=ax)
    lo, hi = _robust(d[numeric])
    if hi > lo:
        pad = (hi - lo) * 0.03
        ax.set_ylim(lo - pad, hi + pad)  # extreme outliers (e.g. hyperinflation) would squash the boxes
    ax.set_title(f"{numeric} by {cat}")
    ax.tick_params(axis="x", rotation=25)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    ax.yaxis.set_major_formatter(fmt)
    return fig


# ---- 7. HEATMAP ---------------------------------------------------------------
def heatmap(df, cols, method="spearman"):
    num = df[cols["numeric"]].dropna(axis=1, how="all")
    if len(num) < 3 or num.shape[1] < 2:
        return _empty()
    corr = num.corr(method=method)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="BrBG", center=0, vmin=-1, vmax=1,
                linewidths=0.5, cbar_kws={"label": f"{method.title()} correlation"}, ax=ax)
    ax.set_title("Correlation matrix of numeric features")
    ax.tick_params(axis="x", rotation=35)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    return fig


# ---- 8. AREA ------------------------------------------------------------------
def area_chart(df, cols, cmap, numeric, cat):
    d = df.dropna(subset=[numeric])
    if d.empty:
        return _empty()
    pv = d.pivot_table(index=cols["date"], columns=cat, values=numeric, aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.stackplot(pv.index, pv.T.values, labels=pv.columns,
                 colors=[cmap[cat].get(c, "#999") for c in pv.columns], alpha=0.9)
    ax.set_title(f"Cumulative {numeric} by {cat}")
    ax.set_xlabel(cols["date"])
    ax.set_ylabel(f"Total {numeric}")
    ax.yaxis.set_major_formatter(fmt)
    ax.legend(title=cat, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.margins(x=0)
    return fig


# ---- 9. COUNT PLOT ------------------------------------------------------------
def count_plot(df, cols, cmap, cat, hue=None):
    snap = snapshot(df, cols)
    if snap.empty:
        return _empty()
    order = snap[cat].value_counts().index
    fig, ax = plt.subplots(figsize=(7, 4.4))
    if hue and hue != cat:
        sns.countplot(data=snap, y=cat, hue=hue, order=order, palette=cmap[hue], ax=ax)
        ax.legend(title=hue, loc="lower right", frameon=False)
    else:
        sns.countplot(data=snap, y=cat, order=order, hue=cat, palette=cmap[cat], legend=False, ax=ax)
    ax.set_title(f"Number of countries by {cat}")
    ax.set_xlabel("Number of countries")
    ax.set_ylabel("")
    return fig


# ---- 10. VIOLIN ---------------------------------------------------------------
def violin(df, cols, cmap, numeric, cat):
    d = df.dropna(subset=[numeric])
    if d.empty:
        return _empty()
    lo, hi = _robust(d[numeric])
    d = d[(d[numeric] >= lo) & (d[numeric] <= hi)]
    order = sorted(d[cat].unique())
    fig, ax = plt.subplots(figsize=(7, 4.4))
    sns.violinplot(data=d, x=cat, y=numeric, order=order, palette=cmap[cat], hue=cat,
                   legend=False, inner="quartile", cut=0, linewidth=1, ax=ax)
    ax.set_title(f"Density of {numeric} by {cat}")
    ax.tick_params(axis="x", rotation=25)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    ax.yaxis.set_major_formatter(fmt)
    return fig


# ---- BONUS: BUBBLE + PAIR PLOT -----------------------------------------------
def bubble(df, cols, cmap, x, y, size, hue):
    d = snapshot(df, cols).dropna(subset=[x, y, size])
    d = d[(d[x] > 0)]
    if d.empty:
        return _empty()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sns.scatterplot(data=d, x=x, y=y, size=size, sizes=(30, 1200), hue=hue, palette=cmap[hue],
                    alpha=0.6, edgecolor="white", legend="brief", ax=ax)
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(fmt)
    ax.set_title(f"{y} vs {x} (bubble size = {size})")
    leg = ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, labelspacing=1.35)
    for text in leg.get_texts():
        label = text.get_text()
        try:
            text.set_text(human(float(label)))
        except ValueError:
            pass
    return fig


def pair_plot(df, cols, cmap, hue, features):
    d = snapshot(df, cols).dropna(subset=features)
    if len(d) < 5:
        return _empty()
    g = sns.pairplot(d, vars=features, hue=hue, palette=cmap[hue], corner=True,
                     plot_kws={"s": 25, "alpha": 0.7}, height=2.0)
    g.figure.suptitle("Pair plot", y=1.02, fontweight="bold")
    return g.figure
