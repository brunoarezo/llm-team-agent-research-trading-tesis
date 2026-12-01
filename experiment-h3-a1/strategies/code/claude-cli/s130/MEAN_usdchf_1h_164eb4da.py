import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_sd": (1.0, 3.5, "float"),
    "k_stop": (0.5, 3.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, n_ma, k_sd, k_stop, hold_max):
    close = df["close"]
    open_ = df["open"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    ret = close.pct_change()
    sd = ret.rolling(window=n_ma, min_periods=n_ma).std()

    lower_band = ma - k_sd * sd * close
    stop_band = lower_band - k_stop * sd * close

    absorption = close > open_

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["absorption"] = absorption
    out["close"] = close
    return out


def generate_signals(df, n_ma, k_sd, k_stop, hold_max):
    ind = indicators(df, n_ma, k_sd, k_stop, hold_max)

    close = df["close"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    stop_band = ind["stop_band"]
    absorption = ind["absorption"]

    valid = ma.notna() & lower_band.notna() & stop_band.notna()

    raw_entry = (close < lower_band) & absorption & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    bars_held = 0

    close_vals = close.values
    ma_vals = ma.values
    stop_vals = stop_band.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                bars_held = 0
        else:
            bars_held += 1
            revert = (not np.isnan(ma_vals[i])) and close_vals[i] > ma_vals[i]
            stop_hit = (not np.isnan(stop_vals[i])) and close_vals[i] < stop_vals[i]
            time_stop = bars_held >= hold_max

            if revert or stop_hit or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                bars_held = 0

    return entries, exits