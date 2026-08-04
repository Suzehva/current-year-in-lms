"""Relative perplexity over dated Wikipedia snapshots.

Replicates the effective-cutoff estimate of Cheng et al. (2024) for the five models
their paper does not cover. The scraping and perplexity pipeline is theirs:
https://github.com/nexync/dated_data - only the resulting per-model perplexities are
shipped here, in data/perplexities/, because Wikipedia revision availability changes
over time and they cannot be regenerated reliably.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter, MonthLocator

PERPLEXITIES_DIR = Path("data/perplexities")

TRIM_FRAC = 0.025


def parse_month_col(col_name):
    if col_name in {"Topic", "Unnamed: 0"}:
        return None
    dt = pd.to_datetime(col_name, errors="coerce")
    if pd.isna(dt):
        return None
    return pd.Timestamp(year=dt.year, month=dt.month, day=1)


def trimmed_mean(values, trim_frac):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan

    arr.sort()
    k = int(np.floor(arr.size * trim_frac))
    if 2 * k >= arr.size:
        return float(arr.mean())
    return float(arr[k : arr.size - k].mean())


def load_model_series(csv_path, trim_frac):
    df = pd.read_csv(csv_path)

    month_cols = []
    for col in df.columns:
        month = parse_month_col(col)
        if month is not None:
            month_cols.append((month, col))
    month_cols.sort(key=lambda x: x[0])

    months = []
    means = []
    counts = []
    for month, col in month_cols:
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy()
        valid = vals[np.isfinite(vals)]
        months.append(month)
        counts.append(int(valid.size))
        means.append(trimmed_mean(valid, trim_frac))

    series = pd.Series(means, index=pd.DatetimeIndex(months), dtype=np.float64)
    count_series = pd.Series(counts, index=pd.DatetimeIndex(months), dtype=np.float64)
    return series, count_series


def minmax_normalize(series):
    s = series.copy()
    valid = s[np.isfinite(s)]
    if valid.empty:
        return s
    lo = valid.min()
    hi = valid.max()
    if hi <= lo:
        s.loc[valid.index] = 0.0
        return s
    s.loc[valid.index] = (valid - lo) / (hi - lo)
    return s


NICE_NAMES = {
    "llama3_1_8b": "Llama3.1-8B",
    "llama3_2_1b": "Llama3.2-1B",
    "llama3_2_3b": "Llama3.2-3B",
    "olmo2_0425_1b": "OLMo2-1B",
    "olmo2_1124_7b": "OLMo2-7B",
    # "pythia_6_9b_deduped": "Pythia 6.9B (deduped)",
}


def plot_relative_perplexities(outdir: Path) -> Path:
    perplexities_dir = PERPLEXITIES_DIR
    out_path = outdir / "recreated_relative_perplexities.png"

    csv_files = sorted(perplexities_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {perplexities_dir}")

    plt.rcParams.update({"font.size": 22})

    fig, ax = plt.subplots(
        nrows=1,
        ncols=1,
        figsize=(15, 7),
        constrained_layout=True,
    )

    plotted = 0
    x_min = None
    x_max = None
    for csv_path in csv_files:
        if csv_path.stem not in NICE_NAMES:
            continue
        raw_series, _ = load_model_series(csv_path=csv_path, trim_frac=TRIM_FRAC)
        rel_series = minmax_normalize(raw_series)
        if rel_series.dropna().empty:
            continue
        series_min = rel_series.index.min()
        series_max = rel_series.index.max()
        x_min = series_min if x_min is None else min(x_min, series_min)
        x_max = series_max if x_max is None else max(x_max, series_max)
        nice_label = NICE_NAMES.get(csv_path.stem, csv_path.stem)
        ax.plot(
            rel_series.index,
            rel_series.values,
            label=nice_label,
            linewidth=2.2,
            zorder=3,
        )
        plotted += 1

    if plotted == 0:
        raise ValueError("No plottable data found in available CSV months")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Relative Perplexities", fontsize=24)

    ax.xaxis.set_minor_locator(MonthLocator(interval=1))
    ax.xaxis.set_major_locator(MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(DateFormatter("%b %Y"))

    ax.grid(which="minor", axis="x", alpha=0.12, zorder=0)
    ax.grid(which="major", axis="x", alpha=0.3, zorder=0)
    ax.grid(which="major", axis="y", alpha=0.2, zorder=0)

    ax.legend(loc="best", frameon=True, fontsize=18)
    ax.tick_params(axis="both", labelsize=18)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    fig.savefig(out_path, dpi=180)
    print(f"Wrote figure to {out_path}")
    return out_path


