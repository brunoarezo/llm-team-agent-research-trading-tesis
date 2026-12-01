import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.2, 3.2, "float"),
    "p_vol": (1.0, 2.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n, k, p_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(n).std()
    vol_sma = volume.rolling(n).mean()
    vol_ratio = volume / vol_sma

    threshold = -k * sigma

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["threshold"] = threshold
    out["vol_sma"] = vol_sma
    out["vol_ratio"] = vol_ratio
    out["capitulation"] = (log_ret <= threshold) & (vol_ratio >= p_vol)
    return out


def generate_signals(df, n, k, p_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(n).std()
    vol_sma = volume.rolling(n).mean()
    vol_ratio = volume / vol_sma

    threshold = -k * sigma

    capitulation = (log_ret <= threshold) & (vol_ratio >= p_vol)
    capitulation = capitulation.fillna(False)

    prev_close = close.shift(1)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    cap_arr = capitulation.values
    close_arr = close.values
    prev_close_arr = prev_close.values
    n_bars = len(df)

    for i in range(n_bars):
        if not in_position:
            if cap_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                recovery_level = prev_close_arr[i]
        else:
            bars_held = i - entry_idx
            if close_arr[i] >= recovery_level or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                recovery_level = np.nan

    return entries, exits