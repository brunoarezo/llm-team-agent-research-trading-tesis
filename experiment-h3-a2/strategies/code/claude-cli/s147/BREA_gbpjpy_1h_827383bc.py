import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (5, 30, "int"),
    "break_n": (10, 60, "int"),
    "pct_comp": (10.0, 50.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hist_n": (100, 500, "int"),
}


def indicators(df, range_n, break_n, pct_comp, vol_mult, hist_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    avg_range = bar_range.rolling(range_n).mean()

    range_pct_rank = avg_range.rolling(hist_n).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    highest_break = high.rolling(break_n).max()
    lowest_break = low.rolling(break_n).min()
    prev_highest_break = highest_break.shift(1)
    prev_lowest_break = lowest_break.shift(1)

    avg_volume = volume.rolling(range_n).mean()
    vol_ratio = volume / avg_volume

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_pct_rank"] = range_pct_rank
    out["prev_highest_break"] = prev_highest_break
    out["prev_lowest_break"] = prev_lowest_break
    out["avg_volume"] = avg_volume
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, range_n, break_n, pct_comp, vol_mult, hist_n):
    ind = indicators(df, range_n, break_n, pct_comp, vol_mult, hist_n)
    close = df["close"]

    contraction = ind["range_pct_rank"] <= pct_comp
    breakout_up = close > ind["prev_highest_break"]
    vol_confirm = ind["vol_ratio"] > vol_mult

    entries = (contraction & breakout_up & vol_confirm).fillna(False)

    breakdown = close < ind["prev_lowest_break"]

    bars_since_entry = pd.Series(np.nan, index=df.index)
    last_entry_idx = None
    bars_since_arr = np.full(len(df), np.nan)
    entries_arr = entries.to_numpy()
    for i in range(len(df)):
        if entries_arr[i]:
            last_entry_idx = i
        if last_entry_idx is not None:
            bars_since_arr[i] = i - last_entry_idx
    bars_since_entry = pd.Series(bars_since_arr, index=df.index)

    time_exit = bars_since_entry >= (3 * break_n)

    exits = (breakdown.fillna(False)) | (time_exit.fillna(False))

    return entries, exits