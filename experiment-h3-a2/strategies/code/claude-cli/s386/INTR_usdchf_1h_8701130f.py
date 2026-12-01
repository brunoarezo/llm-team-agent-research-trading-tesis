import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (6, 11, "int"),
    "range_mult": (1.2, 3.5, "float"),
    "hold_bars": (1, 4, "int"),
    "tp_mult": (0.3, 2.5, "float"),
}


def indicators(df, entry_hour, range_mult, hold_bars, tp_mult):
    prev_open = df["open"].shift(1)
    prev_close = df["close"].shift(1)
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)

    bar_range = df["high"] - df["low"]
    avg_range_20 = bar_range.rolling(window=20, min_periods=20).mean().shift(1)

    prev_range = prev_high - prev_low
    prev_pullback = (prev_close < prev_open).astype(float)
    prev_range_ratio = prev_range / avg_range_20

    hour_of_day = df.index.hour
    is_entry_hour = pd.Series(hour_of_day == entry_hour, index=df.index)

    tp_level = df["high"].shift(hold_bars * 0) * 0  # placeholder, real tp built in signals

    out = pd.DataFrame(index=df.index)
    out["avg_range_20"] = avg_range_20
    out["prev_range"] = prev_range
    out["prev_range_ratio"] = prev_range_ratio
    out["prev_pullback"] = prev_pullback
    out["is_entry_hour"] = is_entry_hour.astype(float)
    return out


def generate_signals(df, entry_hour, range_mult, hold_bars, tp_mult):
    ind = indicators(df, entry_hour, range_mult, hold_bars, tp_mult)

    prev_open = df["open"].shift(1)
    prev_close = df["close"].shift(1)

    valid_range = ind["avg_range_20"].notna() & (ind["avg_range_20"] > 0)

    entry_cond = (
        (ind["is_entry_hour"] == 1.0)
        & (prev_close < prev_open)
        & (ind["prev_range_ratio"] <= range_mult)
        & valid_range
    )

    entries = entry_cond.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()
    avg_range_vals = ind["avg_range_20"].to_numpy()

    for i in entry_idx:
        entry_bar_high = high_vals[i]
        ref_range = avg_range_vals[i]
        if np.isnan(ref_range):
            continue
        target = entry_bar_high + tp_mult * ref_range

        exit_j = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if close_vals[j] > target:
                exit_j = j
                break
        if exit_j is None:
            exit_j = max_j
        if exit_j > i:
            exits.iloc[exit_j] = True

    return entries, exits