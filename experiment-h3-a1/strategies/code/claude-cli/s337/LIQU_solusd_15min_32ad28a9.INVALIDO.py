import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "k": (1.0, 3.5, "float"),
    "v": (1.2, 4.0, "float"),
    "wick_frac": (0.1, 0.5, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, n, k, v, wick_frac, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(n, min_periods=n).std()
    ret_threshold = -k * ret_std

    tick_vol_mean = volume.rolling(n, min_periods=n).mean()
    vol_threshold = v * tick_vol_mean

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    lower_wick_level = df["low"] + wick_frac * bar_range
    close_above_wick_level = close >= lower_wick_level

    close_mean = close.rolling(n, min_periods=n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["ret_threshold"] = ret_threshold
    out["volume"] = volume
    out["tick_vol_mean"] = tick_vol_mean
    out["vol_threshold"] = vol_threshold
    out["bar_range"] = bar_range
    out["lower_wick_level"] = lower_wick_level
    out["close_above_wick_level"] = close_above_wick_level.astype(float)
    out["close_mean"] = close_mean
    return out


def generate_signals(df, n, k, v, wick_frac, hold_max):
    ind = indicators(df, n, k, v, wick_frac, hold_max)

    crash_return = ind["ret"] <= ind["ret_threshold"]
    tick_spike = ind["volume"] >= ind["vol_threshold"]
    absorption = ind["close_above_wick_level"] > 0

    valid = ind["ret_std"].notna() & ind["tick_vol_mean"].notna() & ind["bar_range"].notna()

    entries = crash_return & tick_spike & absorption & valid
    entries = entries.fillna(False)

    close = df["close"]
    close_mean = ind["close_mean"]
    recovered = (close >= close_mean) & close_mean.notna()

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    entry_idx = None

    entries_arr = entries.to_numpy()
    recovered_arr = recovered.to_numpy()

    for i in range(n_bars):
        if in_position:
            bars_in_position += 1
            if recovered_arr[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    return entries, exits