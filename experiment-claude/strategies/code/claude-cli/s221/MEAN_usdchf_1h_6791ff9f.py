import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.0, 3.0, "float"),
    "k_stop": (2.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n, k, k_stop, hold_max):
    close = df["close"]
    m = close.rolling(window=n, min_periods=n).mean()
    s = close.rolling(window=n, min_periods=n).std(ddof=0)

    lower_band = m - k * s
    lower_band_stop = m - k_stop * s

    out = pd.DataFrame(index=df.index)
    out["ma"] = m
    out["std"] = s
    out["lower_band"] = lower_band
    out["lower_band_stop"] = lower_band_stop
    return out


def generate_signals(df, n, k, k_stop, hold_max):
    ind = indicators(df, n, k, k_stop, hold_max)
    m = ind["ma"]
    lower_band = ind["lower_band"]
    lower_band_stop = ind["lower_band_stop"]

    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    valid = m.notna() & lower_band.notna() & lower_band_stop.notna()

    # (a) extensión bajista de la banda, (b) rechazo por cierre interior,
    # (c) barra de reversión confirmada (cierre por encima de la apertura)
    raw_entry_cond = (
        valid
        & (low < lower_band)
        & (close > lower_band)
        & (close > open_)
    )

    n_bars = len(df)
    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    close_vals = close.values
    m_vals = m.values
    lb_stop_vals = lower_band_stop.values
    raw_entry_vals = raw_entry_cond.values
    valid_vals = valid.values

    in_position = False
    bars_in_position = 0

    for i in range(n_bars):
        if in_position:
            bars_in_position += 1
            c = close_vals[i]
            hit_target = bool(valid_vals[i]) and c >= m_vals[i]
            hit_stop = bool(valid_vals[i]) and c < lb_stop_vals[i]
            hit_time = bars_in_position >= hold_max
            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits