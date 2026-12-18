"""
Step 4B - exploratory data analysis for ndfeb-slm.

Usage: python eda_ndfeb.py [--db ndfeb_database.csv] [--outdir eda_figures]

Writes 300-dpi PNGs, eda_summary.txt and eda_flagged_rows.csv (rows worth checking during review).
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from ndfeb_qc import (FOUR_PI, NUMERIC, PROPS, add_qc_columns,
                      normalize_processing, parse_dopant_elements)

# ------------------------------------------------------------------ style
BLUE, ORANGE = "#257de0", "#f47230"          # data / highlighted (suspicious) values
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#c4531a"])

LABELS = {
    "hcj_kOe": "Intrinsic coercivity $H_{cj}$ (kOe)",
    "br_T": "Remanence $B_r$ (T)",
    "bhmax_MGOe": "$(BH)_{max}$ (MGOe)",
    "tc_C": "Curie temperature $T_c$ (°C)",
    "annealing_temp_C": "Annealing temperature (°C)",
    "year": "Year",
}
SHORT = {"hcj_kOe": "Hcj", "br_T": "Br", "bhmax_MGOe": "BHmax", "tc_C": "Tc",
         "annealing_temp_C": "T_anneal", "year": "Year"}


def set_style():
    sns.set_theme(context="paper", style="ticks", font_scale=1.15)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold",
        "axes.titlesize": 11, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100,
    })


def save(fig, out, name):
    fig.savefig(out / name)
    plt.close(fig)
    print(f"  saved {name}")


# ------------------------------------------------------------------ figures
def fig_distributions(df, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    for ax, col in zip(axes.flat, NUMERIC):
        s = df[col].dropna()
        art = np.isclose(s, FOUR_PI)
        bins = np.histogram_bin_edges(s, bins="fd") if len(s) > 10 else 10
        if art.any():
            ax.hist([s[~art], s[art]], bins=bins, stacked=True, color=[BLUE, ORANGE],
                    edgecolor="white", linewidth=0.8,
                    label=["reported value", f"= 12.566 (4π artefact, n={art.sum()})"])
        else:
            ax.hist(s, bins=bins, color=BLUE, edgecolor="white", linewidth=0.8)
        med = s.median()
        ax.axvline(med, color=INK, ls="--", lw=1.2, label=f"median = {med:.3g}")
        ax.legend(loc="best", fontsize=8, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
        ax.set_xlabel(LABELS[col])
        ax.set_ylabel("Papers")
        ax.set_title(f"{SHORT[col]}  (n = {len(s)})", loc="left")
    axes.flat[-1].axis("off")
    fig.tight_layout()
    save(fig, out, "fig1_distributions.png")


def fig_missingness(df, out):
    cols = [c for c in df.columns if not c.startswith("qc_")]
    nn = df[cols].notna().sum().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh(nn.index, nn.values, color=BLUE, height=0.65)
    for y, v in enumerate(nn.values):
        ax.text(v + 3, y, f"{v}  ({100 * v / len(df):.0f}%)", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, len(df) * 1.18)
    ax.set_xlabel(f"Non-null values (of {len(df)} rows)")
    ax.set_title("Field coverage per column", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig2_missingness.png")


def _hbar(series, title, xlabel, out, name, color=BLUE):
    series = series.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(series) + 1.2))
    ax.barh(series.index, series.values, color=color, height=0.65)
    for y, v in enumerate(series.values):
        ax.text(v + series.max() * 0.01, y, str(v), va="center", fontsize=8.5, color=INK2)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, out, name)


def fig_processing(df, out):
    allc = df["processing_method"].map(normalize_processing).value_counts()
    other = int(allc.get("Other", 0) + allc.get("Not reported", 0))
    cats = allc.drop(["Other", "Not reported"], errors="ignore").head(10)
    _hbar(cats, "Top 10 processing routes (normalised)",
          f"Papers  ({other} 'other' / unreported not shown)", out, "fig3_processing_top10.png")
    return cats


def fig_dopants(df, out, top=15):
    c = Counter(e for s in df["dopants"] for e in parse_dopant_elements(s))
    s = pd.Series(dict(c.most_common(top)))
    _hbar(s, f"Top {top} dopant / additive elements", "Papers mentioning the element", out,
          "fig4_dopants_top.png")
    return s


def fig_scatter(df, out):
    pairs = [("br_T", "hcj_kOe"), ("bhmax_MGOe", "hcj_kOe"), ("annealing_temp_C", "hcj_kOe")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (x, y) in zip(axes, pairs):
        d = df[[x, y, "qc_flag_count"]].dropna(subset=[x, y])
        flagged = d["qc_flag_count"] > 0
        if x == "annealing_temp_C":
            ax.axvspan(1000, max(1160, d[x].max() + 10), color=GRID, zorder=0,
                       label="≥ 1000 °C: likely sintering T")
        ax.scatter(d.loc[~flagged, x], d.loc[~flagged, y], s=40, color=BLUE, alpha=0.9,
                   edgecolor="white", linewidth=0.8, label="no QC flag", zorder=3)
        ax.scatter(d.loc[flagged, x], d.loc[flagged, y], s=40, color=ORANGE, alpha=0.9,
                   edgecolor="white", linewidth=0.8, label="QC-flagged row", zorder=3)
        ax.set_xlabel(LABELS[x])
        ax.set_ylabel(LABELS[y])
        title = f"{SHORT[y]} vs {SHORT[x]}  (n = {len(d)})"
        if len(d) >= 5:
            title += f",  Spearman ρ = {d[x].corr(d[y], method='spearman'):.2f}"
        else:
            ax.text(0.5, 0.5, f"Only {len(d)} paper(s) report both values,\nso no trend can be read here.",
                    transform=ax.transAxes, ha="center", va="center", fontsize=9, color=INK2)
        ax.set_title(title, loc="left")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, out, "fig5_scatter.png")


def fig_corr(df, out, min_pairs=10):
    cols = NUMERIC + ["year"]
    r = df[cols].corr(method="spearman", min_periods=3)
    n = df[cols].notna().astype(int).T @ df[cols].notna().astype(int)
    annot = r.round(2).astype(str) + "\nn=" + n.astype(str)
    upper = np.triu(np.ones_like(r, dtype=bool), k=0)          # hide diagonal + upper triangle
    mask = (n < min_pairs) | upper
    annot = annot.where(n >= min_pairs, "n=" + n.astype(str))
    fig, ax = plt.subplots(figsize=(7.2, 6))
    sns.heatmap(r.where(~mask), annot=annot.where(~upper, ""),
                fmt="", cmap=DIVERGING, vmin=-1, vmax=1, square=True, linewidths=1.5, linecolor="white",
                cbar_kws={"label": "Spearman ρ", "shrink": 0.75}, annot_kws={"fontsize": 8.5}, ax=ax)
    labels = [SHORT[c] for c in cols]
    ax.set_xticklabels(labels, rotation=0)
    ax.set_yticklabels(labels, rotation=0)
    ax.grid(False)
    ax.tick_params(length=0)
    ax.set_title(f"Spearman correlation (blank: < {min_pairs} papers report both)", loc="left")
    save(fig, out, "fig6_correlation_heatmap.png")
    return r, n


def fig_years(df, out):
    y = df["year"].dropna().astype(int).value_counts().sort_index()
    full = y.reindex(range(y.index.min(), y.index.max() + 1), fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(full.index, full.values, color=BLUE, width=0.75)
    ax.set_xlabel("Publication year")
    ax.set_ylabel("Papers")
    ax.set_title(f"Papers per year in the dataset (n = {int(y.sum())}; "
                 f"{df['year'].isna().sum()} missing year)", loc="left")
    ax.grid(axis="x", visible=False)
    ax.set_xticks(range((full.index.min() // 5) * 5, full.index.max() + 1, 5))
    save(fig, out, "fig7_papers_per_year.png")
    return y


# ------------------------------------------------------------------ text summary
def iqr_outliers(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    return s[(s < lo) | (s > hi)], lo, hi


def summary(df, cats, dop, r, n, years):
    L = [f"ndfeb_database: {len(df)} rows x {df.shape[1] - 2} columns", ""]
    st = df[NUMERIC].agg(["count", "mean", "median", "std", "min", "max"]).T.round(3)
    L += ["== Key statistics ==", st.to_string(), ""]

    combos = df[PROPS].notna().apply(
        lambda r: "+".join(SHORT[c] for c in PROPS if r[c]) or "none", axis=1).value_counts()
    L += ["== Which properties each paper reports ==", combos.to_string(),
          f"-> {int((df[PROPS].notna().sum(axis=1) == 1).sum())} of {len(df)} rows report only ONE "
          "property: multi-target models will see very few joint examples.", ""]

    L += ["== Data-quality warnings =="]
    for c in PROPS:
        k = int(np.isclose(df[c], FOUR_PI).sum())
        if k:
            L.append(f"  {c}: {k} rows = 12.566 (4π). Almost certainly a unit-conversion artefact; set to NaN.")
    dups = df["title"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True).duplicated(keep=False)
    if dups.any():
        L.append(f"  {dups.sum()} rows share a normalised title (near-duplicate papers): "
                 + "; ".join(df.loc[dups, "title"].str[:60]))
    L.append(f"  {df['doi'].isna().sum()} rows have no DOI; {df['year'].isna().sum()} have no year.")
    L.append(f"  {int((df['annealing_temp_C'] >= 1000).sum())} annealing temps ≥ 1000 °C "
             "(probably sintering temperatures in the wrong column).")
    L.append("")

    L += ["== Statistical outliers (1.5×IQR) =="]
    for c in NUMERIC:
        s = df[c].dropna()
        o, lo, hi = iqr_outliers(s)
        if len(o):
            vals = ", ".join(f"row {i}: {v:g}" for i, v in o.sort_values().items())
            L.append(f"  {c} (fences {lo:.3g} … {hi:.3g}): {vals}")
    L.append("")

    flagged = df[df["qc_flag_count"] > 0].sort_values("qc_flag_count", ascending=False)
    L += [f"== Rule-based QC flags: {len(flagged)} rows (full list in eda_flagged_rows.csv) =="]
    reasons = Counter(f.split(" (")[0] for s in flagged["qc_flags"] for f in s.split("; "))
    L += [f"  {v:3d}  {k}" for k, v in reasons.most_common()]
    L += ["", "  Highest-priority rows (most flags, excluding the annealing-temperature-only rows):"]
    pri = flagged[~flagged["qc_flags"].str.fullmatch(r"annealing_temp ≥ 1000[^;]*")].head(15)
    for i, row in pri.iterrows():
        L.append(f"   row {i:3d} | {str(row['title'])[:70]:70s} | {row['qc_flags']}")
    L.append("")

    L += ["== Top 10 processing routes (normalised) ==", cats.to_string(), "",
          "== Top dopant elements ==", dop.to_string(), "",
          f"== Years: {int(years.index.min())}–{int(years.index.max())}, "
          f"median {int(df['year'].median())}; busiest year {years.idxmax()} ({years.max()} papers) =="]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="ndfeb_database.csv")
    ap.add_argument("--outdir", default="eda_figures")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    set_style()

    df = add_qc_columns(pd.read_csv(args.db))   # index = 0-based row number of the CSV
    print("Writing figures:")
    fig_distributions(df, out)
    fig_missingness(df, out)
    cats = fig_processing(df, out)
    dop = fig_dopants(df, out)
    fig_scatter(df, out)
    r, n = fig_corr(df, out)
    years = fig_years(df, out)

    text = summary(df, cats, dop, r, n, years)
    print("\n" + text)
    (out / "eda_summary.txt").write_text(text, encoding="utf-8")
    (df[df["qc_flag_count"] > 0]
     .sort_values("qc_flag_count", ascending=False)
     .rename_axis("row_id").to_csv(out / "eda_flagged_rows.csv", encoding="utf-8-sig"))
    print(f"\nSaved summary and flagged rows to {out}/")


if __name__ == "__main__":
    main()
