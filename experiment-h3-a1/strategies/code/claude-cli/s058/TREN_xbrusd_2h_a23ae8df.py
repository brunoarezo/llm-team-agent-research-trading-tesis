import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fast_len": (20, 40, "int"),
    "slow_len": (90, 150, "int"),
    "atr_len": (10, 20, "int"),
    "range_lookback": (60, 150, "int"),
    "mult_atr": (2.0, 3.5, "float"),
}


def indicators(df, fast_len, slow_len, atr_len, range_lookback, mult_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(fast_len).mean()
    slow_ma = close.rolling(slow_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    atr_median = atr.rolling(range_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["ma_diff"] = fast_ma - slow_ma
    out["mult_atr"] = mult_atr
    return out


def generate_signals(df, fast_len, slow_len, atr_len, range_lookback, mult_atr):
    ind = indicators(df, fast_len, slow_len, atr_len, range_lookback, mult_atr)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    atr = ind["atr"]
    atr_median = ind["atr_median"]

    cross_up = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
    cross_down = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
    range_expansion = atr > atr_median

    valid = fast_ma.notna() & slow_ma.notna() & atr.notna() & atr_median.notna()

    entries = cross_up & range_expansion & valid
    cross_exit = cross_down & valid

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    running_max = -np.inf

    entries_arr = entries.to_numpy()
    cross_exit_arr = cross_exit.to_numpy()
    close_arr = close.to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if close_arr[i] > running_max:
                running_max = close_arr[i]

            atr_trailing_stop = (
                not np.isnan(atr_arr[i])
                and (running_max - close_arr[i]) >= mult_atr * atr_arr[i]
            )

            if cross_exit_arr[i] or atr_trailing_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                running_max = -np.inf
        else:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                running_max = close_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits