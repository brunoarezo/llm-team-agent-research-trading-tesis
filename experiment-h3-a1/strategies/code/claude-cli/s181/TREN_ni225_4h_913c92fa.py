import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (10, 40, "int"),
    "ma_slow": (40, 120, "int"),
    "slope_n": (5, 30, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, ma_fast, ma_slow, slope_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()
    slow_ma_slope = slow_ma - slow_ma.shift(slope_n)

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

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["slow_ma_slope"] = slow_ma_slope
    out["atr"] = atr
    return out


def generate_signals(df, ma_fast, ma_slow, slope_n, stop_atr):
    ind = indicators(df, ma_fast, ma_slow, slope_n, stop_atr)
    close = df["close"]

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    slope = ind["slow_ma_slope"]
    atr = ind["atr"]

    cross_up = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
    cross_down = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
    slope_ok = slope > 0
    raw_entry = cross_up & slope_ok

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_close = -np.inf
    valid_start = max(ma_fast, ma_slow, slope_n, 14)

    for i in range(len(df)):
        if i < valid_start:
            continue

        c = close.iloc[i]
        a = atr.iloc[i]

        if in_position:
            highest_close = max(highest_close, c)
            stop_hit = (not np.isnan(a)) and (c < highest_close - stop_atr * a)
            cd = bool(cross_down.iloc[i])

            if cd or stop_hit:
                exits.iloc[i] = True
                in_position = False
                highest_close = -np.inf
        else:
            if bool(raw_entry.iloc[i]) and not np.isnan(a):
                entries.iloc[i] = True
                in_position = True
                highest_close = c

    return entries, exits