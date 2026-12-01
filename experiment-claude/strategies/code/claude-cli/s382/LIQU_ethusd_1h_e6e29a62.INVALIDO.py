import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "mult_vol": (1.2, 4.0, "float"),
    "stop_k": (0.5, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_vol, k_caida, mult_vol, stop_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(n_vol, min_periods=n_vol).std()
    vol_median = volume.rolling(n_vol, min_periods=n_vol).median()
    rng = high - low

    cascade_cond = (ret <= -k_caida * ret_std) & (volume >= mult_vol * vol_median)

    low_prev = low.shift(1)
    rng_prev = rng.shift(1)
    no_new_low = low >= low_prev
    tighter_range = rng < rng_prev
    absorption_cond = no_new_low & tighter_range

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_median"] = vol_median
    out["range"] = rng
    out["cascade_cond"] = cascade_cond.astype(float)
    out["absorption_cond"] = absorption_cond.astype(float)
    out["low_A"] = low.where(cascade_cond).ffill()
    out["high_A"] = high.where(cascade_cond).ffill()
    out["stop_level"] = out["low_A"] - stop_k * ret_std

    return out


def generate_signals(df, n_vol, k_caida, mult_vol, stop_k, hold_max):
    ind = indicators(df, n_vol, k_caida, mult_vol, stop_k, hold_max)
    close = df["close"]
    n = len(df)

    cascade_cond = ind["cascade_cond"].astype(bool)
    absorption_cond = ind["absorption_cond"].astype(bool)

    # Barra A es la de hace dos barras (shift 2), barra B es la anterior (shift 1).
    cascade_two_back = cascade_cond.shift(2).fillna(False)
    absorption_one_back = absorption_cond.shift(1).fillna(False)

    entries_raw = cascade_two_back & absorption_one_back

    high_A = ind["high_A"].shift(1)
    low_A = ind["low_A"].shift(1)
    stop_level = ind["stop_level"].shift(1)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    ref_high_A = np.nan
    ref_stop = np.nan

    entries_raw_arr = entries_raw.values
    close_arr = close.values
    high_A_arr = high_A.values
    stop_level_arr = stop_level.values

    for i in range(n):
        if not in_position:
            if entries_raw_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                ref_high_A = high_A_arr[i]
                ref_stop = stop_level_arr[i]
        else:
            bars_held = i - entry_idx
            cond_recover = (not np.isnan(ref_high_A)) and close_arr[i] > ref_high_A
            cond_stop = (not np.isnan(ref_stop)) and close_arr[i] < ref_stop
            cond_time = bars_held >= hold_max

            if cond_recover or cond_stop or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                ref_high_A = np.nan
                ref_stop = np.nan

    return entries, exits