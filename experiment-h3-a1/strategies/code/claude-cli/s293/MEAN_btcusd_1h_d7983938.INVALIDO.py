import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k": (1.5, 4.0, "float"),
    "f": (0.1, 0.7, "float"),
    "tp_sigma": (0.5, 4.0, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, n_vol, k, f, tp_sigma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    r = np.log(close / close.shift(1))
    sigma = r.rolling(window=n_vol, min_periods=n_vol).std()
    sigma_prev = sigma.shift(1)

    vol_prev = volume.shift(1)

    range_ = (high - low)
    recovery_level = low + f * range_

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma_prev"] = sigma_prev
    out["threshold"] = -k * sigma_prev
    out["volume"] = volume
    out["vol_prev"] = vol_prev
    out["recovery_level"] = recovery_level
    out["close"] = close
    out["tp_level"] = close * (1 + tp_sigma * sigma_prev)

    return out


def generate_signals(df, n_vol, k, f, tp_sigma, hold_max):
    ind = indicators(df, n_vol, k, f, tp_sigma, hold_max)

    r = ind["r"]
    sigma_prev = ind["sigma_prev"]
    volume = ind["volume"]
    vol_prev = ind["vol_prev"]
    close = ind["close"]
    recovery_level = ind["recovery_level"]

    cond_drop = r < (-k * sigma_prev)
    cond_exhaustion = volume < vol_prev
    cond_recovery = close > recovery_level

    entries = (cond_drop & cond_exhaustion & cond_recovery).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_idx = -1
    in_position = False

    close_vals = close.values
    sigma_vals = sigma_prev.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i
        else:
            sig = sigma_vals[entry_idx]
            if np.isnan(sig):
                sig = 0.0
            tp_price = entry_price * (1 + tp_sigma * sig)
            bars_held = i - entry_idx
            if close_vals[i] >= tp_price or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1

    return entries, exits