import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (30, 100, "int"),
    "slope_ma": (10, 50, "int"),
    "slope_lb": (3, 20, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, ma_fast, ma_slow, slope_ma, slope_lb, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    slope_base = close.rolling(slope_ma).mean()
    slope_ref = slope_base.shift(slope_lb)
    slope = slope_base - slope_ref

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(
        {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "slope_base": slope_base,
            "slope": slope,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_fast, ma_slow, slope_ma, slope_lb, atr_mult):
    ind = indicators(df, ma_fast, ma_slow, slope_ma, slope_lb, atr_mult)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    slope = ind["slope"]
    atr = ind["atr"]
    close = df["close"]

    fast_above = fast_ma > slow_ma
    fast_above_prev = fast_above.shift(1).fillna(False)

    cross_up = fast_above & (~fast_above_prev)
    cross_down = (~fast_above) & fast_above_prev

    slope_positive = slope > 0

    raw_entry = (cross_up & slope_positive).values
    raw_cross_down = cross_down.values
    close_vals = close.values
    atr_vals = atr.values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    stop_price = np.nan

    for i in range(n):
        if in_position:
            hit_stop = (not np.isnan(stop_price)) and (close_vals[i] < stop_price)
            if raw_cross_down[i] or hit_stop:
                exits.iat[i] = True
                in_position = False
                stop_price = np.nan
        else:
            if raw_entry[i] and not np.isnan(atr_vals[i]):
                entries.iat[i] = True
                in_position = True
                stop_price = close_vals[i] - atr_mult * atr_vals[i]

    return entries, exits