import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (20, 150, "int"),
    "drop_len": (2, 10, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "regime_len": (80, 320, "int"),
    "max_hold": (4, 30, "int"),
}


def indicators(df, vol_len, drop_len, z_entry, regime_len, max_hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    sigma = log_ret.rolling(vol_len).std()

    cum_log_ret = np.log(close / close.shift(drop_len))

    denom = sigma * math.sqrt(drop_len)
    z = cum_log_ret / denom.replace(0.0, np.nan)

    sma_regime = close.rolling(regime_len).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["cum_log_ret"] = cum_log_ret
    out["z"] = z
    out["sma_regime"] = sma_regime
    out["uptrend"] = close > sma_regime

    return out


def generate_signals(df, vol_len, drop_len, z_entry, regime_len, max_hold):
    close = df["close"]
    ind = indicators(df, vol_len, drop_len, z_entry, regime_len, max_hold)

    z = ind["z"]
    uptrend = ind["uptrend"]

    raw_entry = (z <= -z_entry) & uptrend
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    z_vals = z.values
    uptrend_vals = uptrend.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1

            z_i = z_vals[i]
            z_back_to_zero = (not np.isnan(z_i)) and (z_i >= 0.0)
            time_stop = bars_held >= max_hold
            regime_broken = not bool(uptrend_vals[i])

            if z_back_to_zero or time_stop or regime_broken:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits