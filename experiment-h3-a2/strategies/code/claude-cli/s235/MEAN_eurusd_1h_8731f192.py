import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 50, "int"),
    "k": (1.0, 3.0, "float"),
    "asia_start": (0, 23, "int"),
    "hold_max": (4, 72, "int"),
}


def indicators(df, n, k, asia_start, hold_max):
    close = df["close"]
    ma = close.rolling(window=n, min_periods=n).mean()
    std = close.rolling(window=n, min_periods=n).std(ddof=0)
    lower_band = ma - k * std

    hour = pd.Series(
        pd.DatetimeIndex(df.index).hour.astype(float), index=df.index
    )
    window_len = 6.0
    offset = (hour - float(asia_start)) % 24.0
    in_window = (offset < window_len).astype(float)
    dist_to_band = close - lower_band

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["hour"] = hour
    out["in_asia_window"] = in_window
    out["dist_to_band"] = dist_to_band
    return out


def generate_signals(df, n, k, asia_start, hold_max):
    close = df["close"].to_numpy(copy=True)
    low = df["low"].to_numpy(copy=True)
    n_bars = len(df)

    ma_series = df["close"].rolling(window=n, min_periods=n).mean()
    std_series = df["close"].rolling(window=n, min_periods=n).std(ddof=0)
    ma = ma_series.to_numpy(copy=True)
    std = std_series.to_numpy(copy=True)

    hour = pd.DatetimeIndex(df.index).hour.to_numpy(copy=True).astype(np.int64)
    window_len = 6
    offset = (hour - int(asia_start)) % 24
    in_window = offset < window_len

    lower_band = ma - k * std
    valid = ~np.isnan(ma) & ~np.isnan(std)
    cand_entry = in_window & valid & (close < lower_band) & (close > low)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_idx = -1

    for t in range(n_bars):
        if in_position:
            bars_held = t - entry_idx
            exit_now = False
            if valid[t] and close[t] >= ma[t]:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            if exit_now:
                exits[t] = True
                in_position = False
                entry_idx = -1
        else:
            if cand_entry[t]:
                entries[t] = True
                in_position = True
                entry_idx = t

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s