import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_period": (10, 50, "int"),
    "slow_period": (80, 200, "int"),
    "vol_lookback": (60, 200, "int"),
    "atr_period": (20, 80, "int"),
    "atr_mult": (1.5, 4.0, "float"),
}


def indicators(df, fast_period, slow_period, vol_lookback, atr_period, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    fast_ma = close.rolling(fast_period).mean()
    slow_ma = close.rolling(slow_period).mean()

    vol_median = volume.rolling(vol_lookback).median().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    ma_diff = fast_ma - slow_ma

    out = pd.DataFrame(
        {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "ma_diff": ma_diff,
            "volume": volume,
            "vol_median": vol_median,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_period, slow_period, vol_lookback, atr_period, atr_mult):
    ind = indicators(df, fast_period, slow_period, vol_lookback, atr_period, atr_mult)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    vol_median = ind["vol_median"]
    volume = ind["volume"]
    atr = ind["atr"]
    close = df["close"]

    diff = fast_ma - slow_ma
    prev_diff = diff.shift(1)

    cross_up = (prev_diff <= 0) & (diff > 0)
    cross_down = (prev_diff >= 0) & (diff < 0)

    vol_confirm = volume > vol_median

    entries = cross_up & vol_confirm
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = -np.inf

    close_vals = close.values
    entries_vals = entries.values
    cross_down_vals = cross_down.fillna(False).values
    atr_vals = atr.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if close_vals[i] > running_max:
                running_max = close_vals[i]

            trailing_stop_hit = False
            if not np.isnan(atr_vals[i]):
                trailing_stop_hit = close_vals[i] < (running_max - atr_mult * atr_vals[i])

            ma_exit = cross_down_vals[i]

            if ma_exit or trailing_stop_hit:
                exits_vals[i] = True
                in_position = False
                running_max = -np.inf
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            running_max = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits