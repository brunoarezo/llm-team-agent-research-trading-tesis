import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "k": (1.2, 3.5, "float"),
    "close_quartil": (0.1, 0.4, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n, k, close_quartil, hold_bars):
    rng = df["high"] - df["low"]
    median_rng = rng.rolling(n, min_periods=n).median()
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)
    bar_return = df["close"] - df["open"]

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["median_range"] = median_rng
    out["close_pos"] = close_pos
    out["bar_return"] = bar_return
    out["range_ratio"] = rng / median_rng.replace(0, np.nan)
    return out


def generate_signals(df, n, k, close_quartil, hold_bars):
    ind = indicators(df, n, k, close_quartil, hold_bars)

    extreme_range = ind["range"] > (k * ind["median_range"])
    weak_close = ind["close_pos"] < close_quartil
    negative_bar = ind["bar_return"] < 0

    entries = (extreme_range & weak_close & negative_bar).fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()

    for i in entry_idx:
        entry_high = high_vals[i]
        exit_pos = min(i + hold_bars, n_bars - 1)
        for j in range(i + 1, min(i + hold_bars, n_bars - 1) + 1):
            if close_vals[j] > entry_high:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits