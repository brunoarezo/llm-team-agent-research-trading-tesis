import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (60, 600, "int"),
    "z": (0.8, 2.5, "float"),
    "h": (24, 96, "int"),
}

DROP_BARS = 4


def indicators(df, w, z, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    sigma_w = log_ret.rolling(window=w, min_periods=w).std()

    drop_raw = close - close.shift(DROP_BARS)
    norm_denom = sigma_w.shift(1) * math.sqrt(DROP_BARS)
    drop_z = drop_raw / norm_denom

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_48 = tr.rolling(window=48, min_periods=48).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma_w"] = sigma_w
    out["drop_raw"] = drop_raw
    out["drop_z"] = drop_z
    out["atr_48"] = atr_48
    return out


def generate_signals(df, w, z, h):
    close = df["close"]
    ind = indicators(df, w, z, h)
    drop_z = ind["drop_z"]
    atr_48 = ind["atr_48"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hour_ok = True
    if hasattr(df.index, "hour"):
        hour_ok_series = df.index.hour != 0
    else:
        hour_ok_series = pd.Series(True, index=df.index)

    cond_drop = drop_z <= -z
    cond_entry_raw = cond_drop & hour_ok_series & drop_z.notna()

    close_vals = close.values
    atr_vals = atr_48.values
    cond_entry_vals = cond_entry_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            target_price = entry_price + 4.0 * entry_atr
            stop_price = entry_price - 2.5 * entry_atr

            hit_target = (not np.isnan(target_price)) and (close_vals[t] > target_price)
            hit_stop = (not np.isnan(stop_price)) and (close_vals[t] < stop_price)

            if bars_held >= h and not hit_stop:
                exits_arr[t] = True
                in_position = False
            elif bars_held < h:
                if hit_stop:
                    exits_arr[t] = True
                    in_position = False
                elif hit_target and bars_held >= h:
                    exits_arr[t] = True
                    in_position = False
            else:
                if hit_stop or hit_target:
                    exits_arr[t] = True
                    in_position = False

            if in_position and bars_held >= h:
                exits_arr[t] = True
                in_position = False
        else:
            if cond_entry_vals[t] and not np.isnan(atr_vals[t]):
                entries_arr[t] = True
                in_position = True
                entry_idx = t
                entry_price = close_vals[t]
                entry_atr = atr_vals[t]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits