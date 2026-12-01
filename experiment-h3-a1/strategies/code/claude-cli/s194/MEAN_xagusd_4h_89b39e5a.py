import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "p": (0.05, 0.30, "float"),
    "m": (1.2, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n, p, m, hold_max):
    high_n = df["high"].rolling(n, min_periods=n).max()
    low_n = df["low"].rolling(n, min_periods=n).min()
    range_n = high_n - low_n

    close_pos = (df["close"] - low_n) / range_n.replace(0, np.nan)

    vol_mean_n = df["volume"].rolling(n, min_periods=n).mean()
    vol_ratio = df["volume"] / vol_mean_n.replace(0, np.nan)

    sma_n = df["close"].rolling(n, min_periods=n).mean()

    out = pd.DataFrame(index=df.index)
    out["high_n"] = high_n
    out["low_n"] = low_n
    out["range_n"] = range_n
    out["close_pos"] = close_pos
    out["vol_mean_n"] = vol_mean_n
    out["vol_ratio"] = vol_ratio
    out["sma_n"] = sma_n
    return out


def generate_signals(df, n, p, m, hold_max):
    ind = indicators(df, n, p, m, hold_max)

    close_pos = ind["close_pos"]
    vol_ratio = ind["vol_ratio"]
    sma_n = ind["sma_n"]

    raw_entry = (close_pos < p) & (vol_ratio >= m)
    raw_entry = raw_entry.fillna(False)

    above_sma = df["close"] > sma_n
    above_sma = above_sma.fillna(False)

    n_rows = len(df)
    entries = np.zeros(n_rows, dtype=bool)
    exits = np.zeros(n_rows, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    above_sma_arr = above_sma.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n_rows):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            time_exit = bars_in_trade >= hold_max
            sma_exit = above_sma_arr[i]
            if sma_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits