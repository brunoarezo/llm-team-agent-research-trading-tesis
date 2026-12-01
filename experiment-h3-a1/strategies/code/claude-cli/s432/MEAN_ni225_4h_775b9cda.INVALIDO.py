import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (10, 120, "int"),
    "vol_len": (30, 220, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "down_bars": (2, 5, "int"),
    "max_hold": (6, 48, "int"),
}


def indicators(df, ma_len, vol_len, k_sigma, down_bars, max_hold):
    close = df["close"]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window=vol_len, min_periods=vol_len).std()

    horizon_scale = math.sqrt(ma_len)
    threshold = k_sigma * vol * horizon_scale

    deviation = close - ma
    dev_in_sigma = deviation / (threshold.replace(0, np.nan))

    down_tick = (close < close.shift(1)).astype(float)
    down_count_5 = down_tick.rolling(window=5, min_periods=5).sum()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["vol"] = vol
    out["threshold"] = threshold
    out["deviation"] = deviation
    out["dev_in_sigma"] = dev_in_sigma
    out["down_count_5"] = down_count_5
    return out


def generate_signals(df, ma_len, vol_len, k_sigma, down_bars, max_hold):
    close = df["close"]
    ind = indicators(df, ma_len, vol_len, k_sigma, down_bars, max_hold)

    ma = ind["ma"]
    threshold = ind["threshold"]
    deviation = ind["deviation"]
    down_count_5 = ind["down_count_5"]

    oversold = (deviation < -threshold) & threshold.notna()
    sustained_fall = down_count_5 >= down_bars

    raw_entry = oversold & sustained_fall & ma.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1

    raw_entry_vals = raw_entry.values
    close_vals = close.values
    ma_vals = ma.values

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = (not np.isnan(ma_vals[i])) and close_vals[i] >= ma_vals[i]
            timed_out = bars_held >= max_hold
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_idx = -1
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                entry_idx = i

    return entries, exits