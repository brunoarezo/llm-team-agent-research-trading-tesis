import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (30, 120, "int"),
    "trend_n": (100, 300, "int"),
    "k_entry": (1.2, 3.0, "float"),
    "k_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_n, trend_n, k_entry, k_stop, hold_max):
    close = df["close"]

    m = close.rolling(ma_n).mean()
    s = close.rolling(ma_n).std()
    trend_m = close.rolling(trend_n).mean()

    lower_entry = m - k_entry * s
    lower_stop = m - k_stop * s

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["s"] = s
    out["trend_m"] = trend_m
    out["lower_entry"] = lower_entry
    out["lower_stop"] = lower_stop
    out["dist_to_mean"] = close - m
    return out


def generate_signals(df, ma_n, trend_n, k_entry, k_stop, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, trend_n, k_entry, k_stop, hold_max)

    m = ind["m"]
    trend_m = ind["trend_m"]
    lower_entry = ind["lower_entry"]
    lower_stop = ind["lower_stop"]

    below_band = close < lower_entry
    below_band_prev = below_band.shift(1).fillna(False)
    uptrend_intact = close > trend_m

    entries = below_band & (~below_band_prev) & uptrend_intact
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_idx = np.flatnonzero(entries.to_numpy())
    entry_set = set(entry_idx.tolist())

    close_vals = close.to_numpy()
    m_vals = m.to_numpy()
    lower_stop_vals = lower_stop.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            reached_mean = (not np.isnan(m_vals[i])) and close_vals[i] >= m_vals[i]
            hit_stop = (not np.isnan(lower_stop_vals[i])) and close_vals[i] < lower_stop_vals[i]
            timed_out = bars_in_trade >= hold_max

            if reached_mean or hit_stop or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                if i in entry_set:
                    in_position = True
                    bars_in_trade = 0
        else:
            if i in entry_set:
                in_position = True
                bars_in_trade = 0

    return entries, exits