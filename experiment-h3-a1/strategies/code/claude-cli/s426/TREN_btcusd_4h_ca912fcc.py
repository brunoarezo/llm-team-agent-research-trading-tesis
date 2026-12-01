import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_len": (10, 70, "int"),
    "ma_len": (30, 220, "int"),
    "atr_len": (10, 40, "int"),
    "atr_mult": (1.5, 4.5, "float"),
}


def indicators(df, donchian_len, ma_len, atr_len, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_len).max().shift(1)
    ma = close.rolling(ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["ma"] = ma
    out["atr"] = atr
    out["close"] = close
    return out


def generate_signals(df, donchian_len, ma_len, atr_len, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_len).max().shift(1)
    ma = close.rolling(ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    breakout = close > donchian_high
    above_ma = close > ma
    entries_raw = (breakout & above_ma).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_peak_close = -np.inf

    close_vals = close.values
    ma_vals = ma.values
    atr_vals = atr.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        c = close_vals[i]
        m = ma_vals[i]
        a = atr_vals[i]

        if in_position:
            running_peak_close = max(running_peak_close, c)

            trail_stop_hit = False
            if not math.isnan(a):
                trail_stop_hit = c <= (running_peak_close - atr_mult * a)

            below_ma = (not math.isnan(m)) and (c < m)

            if trail_stop_hit or below_ma:
                exits.iloc[i] = True
                in_position = False
                running_peak_close = -np.inf
        else:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                running_peak_close = c

    return entries, exits