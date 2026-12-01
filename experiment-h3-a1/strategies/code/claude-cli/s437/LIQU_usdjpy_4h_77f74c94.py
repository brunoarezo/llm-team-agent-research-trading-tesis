import numpy as np
import pandas as pd

PARAM_SPACE = {
    "m": (3, 20, "int"),
    "d": (0.5, 3.0, "float"),
    "mean_win": (20, 250, "int"),
    "hold": (5, 40, "int"),
}


def indicators(df, m, d, mean_win, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr24 = tr.rolling(24, min_periods=24).mean()

    cum_ret = close / close.shift(m) - 1.0
    rolling_min_close = close.rolling(m, min_periods=m).min()
    is_bar_min = (close <= rolling_min_close)

    sma_mean = close.rolling(mean_win, min_periods=mean_win).mean()

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr24
    out["cum_ret"] = cum_ret
    out["threshold"] = -d * (atr24 / close.shift(m))
    out["is_bar_min"] = is_bar_min.astype(float)
    out["sma_mean"] = sma_mean
    return out


def generate_signals(df, m, d, mean_win, hold):
    close = df["close"]
    ind = indicators(df, m, d, mean_win, hold)

    cum_ret = ind["cum_ret"]
    threshold = ind["threshold"]
    is_bar_min = ind["is_bar_min"] > 0.5
    sma_mean = ind["sma_mean"]

    condition = (cum_ret <= threshold) & is_bar_min
    condition = condition.fillna(False)

    prev_condition = condition.shift(1).fillna(False)
    raw_entry = condition & (~prev_condition)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    sma_vals = sma_mean.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            sma_val = sma_vals[i]
            above_mean = (not np.isnan(sma_val)) and (close_vals[i] > sma_val)
            if above_mean or bars_held >= hold:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits