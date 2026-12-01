import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "ext_n": (4, 20, "int"),
    "decay": (0.3, 0.9, "float"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, n, k, ext_n, decay, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    m = close.rolling(n, min_periods=n).mean()
    s = close.rolling(n, min_periods=n).std()

    lower_band = m - k * s
    upper_band = m  # salida al volver a la media

    vol_avg_ext = volume.rolling(ext_n, min_periods=ext_n).mean()
    vol_ratio = volume / vol_avg_ext

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["s"] = s
    out["lower_band"] = lower_band
    out["vol_avg_ext"] = vol_avg_ext
    out["vol_ratio"] = vol_ratio
    out["close_pos_in_range"] = close_pos_in_range
    return out


def generate_signals(df, n, k, ext_n, decay, hold_bars):
    close = df["close"]

    ind = indicators(df, n, k, ext_n, decay, hold_bars)
    m = ind["m"]
    lower_band = ind["lower_band"]
    vol_ratio = ind["vol_ratio"]
    close_pos_in_range = ind["close_pos_in_range"]

    k_stop = k * 1.5
    stop_band = m - k_stop * ind["s"]

    valid = m.notna() & lower_band.notna() & vol_ratio.notna() & close_pos_in_range.notna()

    entry_cond = (
        (close < lower_band)
        & (vol_ratio < decay)
        & (close_pos_in_range > 0.5)
        & valid
    )

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    m_vals = m.values
    stop_vals = stop_band.values
    entry_vals = entry_cond.values
    valid_vals = valid.values

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False
            if valid_vals[i]:
                if close_vals[i] >= m_vals[i]:
                    exit_now = True
                elif close_vals[i] < stop_vals[i]:
                    exit_now = True
            if bars_in_pos >= hold_bars:
                exit_now = True
            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits