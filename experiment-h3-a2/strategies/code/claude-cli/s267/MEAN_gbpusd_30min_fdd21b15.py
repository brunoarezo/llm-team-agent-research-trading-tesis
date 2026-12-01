import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_n": (10, 60, "int"),
    "ret_k": (0.5, 3.0, "float"),
    "vol_ratio": (0.2, 1.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, vol_n, ret_k, vol_ratio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - prev_close
    bar_return_atr = bar_return / atr

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()
    vol_rel = volume / vol_median

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["bar_return_atr"] = bar_return_atr
    out["vol_median"] = vol_median
    out["vol_rel"] = vol_rel
    return out


def generate_signals(df, atr_n, vol_n, ret_k, vol_ratio, hold_max):
    ind = indicators(df, atr_n, vol_n, ret_k, vol_ratio, hold_max)
    close = df["close"]

    raw_setup = (ind["bar_return_atr"] < -ret_k) & (ind["vol_rel"] < vol_ratio)
    raw_setup = raw_setup.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    setup_vals = raw_setup.to_numpy()

    in_position = False
    target_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = close_vals[i] >= target_level
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                target_level = np.nan
                bars_held = 0
            continue

        if setup_vals[i] and i >= 1:
            entries[i] = True
            in_position = True
            target_level = close_vals[i - 1]
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s