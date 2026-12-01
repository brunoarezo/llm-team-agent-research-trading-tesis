import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "act_mult": (1.2, 4.0, "float"),
    "ma_n": (20, 200, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_n, k_sigma, act_mult, ma_n, hold_bars):
    close = df["close"]
    volume = df["volume"]

    r = close.pct_change()
    sigma = r.rolling(vol_n, min_periods=vol_n).std()

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()
    act_ratio = volume / vol_median

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    drop_threshold = -k_sigma * sigma

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["drop_threshold"] = drop_threshold
    out["act_ratio"] = act_ratio
    out["ma"] = ma
    out["above_ma"] = close > ma

    return out


def generate_signals(df, vol_n, k_sigma, act_mult, ma_n, hold_bars):
    ind = indicators(df, vol_n, k_sigma, act_mult, ma_n, hold_bars)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    capitulation = ind["r"] < ind["drop_threshold"]
    forced_flow = ind["act_ratio"] >= act_mult
    uptrend = ind["above_ma"]

    valid = ind["sigma"].notna() & ind["ma"].notna()

    entry_signal = capitulation & forced_flow & uptrend & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_sigma = np.nan

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    entry_sig_vals = entry_signal.values
    sigma_vals = ind["sigma"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_level = entry_low - k_sigma * entry_sigma
            target_hit = close_vals[i] > entry_high
            stop_hit = close_vals[i] < stop_level
            time_hit = bars_in_trade >= hold_bars

            if target_hit or stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                entry_sigma = np.nan
            continue

        if entry_sig_vals[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_trade = 0
            entry_idx = i
            entry_high = high_vals[i]
            entry_low = low_vals[i]
            entry_sigma = sigma_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits