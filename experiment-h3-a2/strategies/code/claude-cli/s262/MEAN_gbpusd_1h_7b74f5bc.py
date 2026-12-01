import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.0, 3.0, "float"),
    "p": (0.2, 0.5, "float"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, n, k, p, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=n, min_periods=n).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    sma = close.rolling(window=n, min_periods=n).mean()

    mid_point = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["sma"] = sma
    out["mid_point"] = mid_point
    return out


def generate_signals(df, n, k, p, hold_max):
    ind = indicators(df, n, k, p, hold_max)

    close = df["close"]

    range_ratio = ind["range_ratio"]
    close_pos = ind["close_pos"]
    sma = ind["sma"]
    mid_point = ind["mid_point"]

    capitulation = (
        (range_ratio > k)
        & (close_pos < p)
        & (close < sma)
    )

    entries = capitulation.fillna(False)

    n_rows = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]

    close_vals = close.values
    sma_vals = sma.values
    mid_vals = mid_point.values

    for i in entry_idx:
        signal_mid = mid_vals[i]
        limit = min(n_rows - 1, i + hold_max)
        exit_pos = None
        for j in range(i + 1, limit + 1):
            if np.isnan(sma_vals[j]):
                continue
            if close_vals[j] > sma_vals[j] or close_vals[j] >= signal_mid:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        if exit_pos < n_rows:
            exits.iloc[exit_pos] = True

    return entries, exits