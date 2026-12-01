import numpy as np
import pandas as pd

PARAM_SPACE = {
    "fast_ma": (10, 40, "int"),
    "slow_ma": (60, 220, "int"),
    "slope_n": (5, 40, "int"),
    "k_dev": (1.0, 3.5, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, fast_ma, slow_ma, slope_n, k_dev, max_hold):
    close = df["close"]

    fast_mean = close.rolling(fast_ma).mean()
    ret = close.pct_change()
    fast_std = ret.rolling(fast_ma).std()
    lower_band = fast_mean - k_dev * fast_std * close

    slow_mean = close.rolling(slow_ma).mean()
    slow_mean_prev = slow_mean.shift(slope_n)
    slope_ok = slow_mean > slow_mean_prev

    out = pd.DataFrame(index=df.index)
    out["fast_mean"] = fast_mean
    out["fast_std"] = fast_std
    out["lower_band"] = lower_band
    out["slow_mean"] = slow_mean
    out["slow_mean_prev"] = slow_mean_prev
    out["slope_ok"] = slope_ok.astype(float)
    return out


def generate_signals(df, fast_ma, slow_ma, slope_n, k_dev, max_hold):
    close = df["close"]
    ind = indicators(df, fast_ma, slow_ma, slope_n, k_dev, max_hold)

    fast_mean = ind["fast_mean"]
    lower_band = ind["lower_band"]
    slope_ok = ind["slow_mean"] > ind["slow_mean_prev"]

    valid = fast_mean.notna() & lower_band.notna() & ind["slow_mean"].notna() & ind["slow_mean_prev"].notna()

    raw_entry = (close < lower_band) & slope_ok & valid
    raw_exit_signal = (close > fast_mean) & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    raw_entry_arr = raw_entry.to_numpy()
    raw_exit_arr = raw_exit_signal.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if raw_exit_arr[i] or bars_in_pos >= max_hold:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits