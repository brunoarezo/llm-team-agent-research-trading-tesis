import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_n": (40, 220, "int"),
    "breakout_n": (10, 70, "int"),
    "atr_n": (10, 35, "int"),
    "trail_atr": (1.0, 5.0, "float"),
    "stop_frac": (0.005, 0.04, "float"),
}


def indicators(df, sma_n, breakout_n, atr_n, trail_atr, stop_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    rolling_max_close = close.rolling(breakout_n, min_periods=breakout_n).max()
    is_breakout = close >= rolling_max_close

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    sma_stop_level = sma * (1 - stop_frac)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["rolling_max_close"] = rolling_max_close
    out["is_breakout"] = is_breakout
    out["atr"] = atr
    out["sma_stop_level"] = sma_stop_level
    out["trail_atr_distance"] = trail_atr * atr
    return out


def generate_signals(df, sma_n, breakout_n, atr_n, trail_atr, stop_frac):
    close = df["close"]
    ind = indicators(df, sma_n, breakout_n, atr_n, trail_atr, stop_frac)

    sma = ind["sma"]
    atr = ind["atr"]
    is_breakout = ind["is_breakout"]
    sma_stop_level = ind["sma_stop_level"]

    valid = sma.notna() & atr.notna()

    uptrend = close > sma
    entry_signal = (uptrend & is_breakout & valid).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_close = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    sma_stop_vals = sma_stop_level.values
    entry_vals = entry_signal.values
    valid_vals = valid.values

    for i in range(n):
        c = close_vals[i]
        if not in_position:
            if entry_vals[i]:
                in_position = True
                peak_close = c
                entries.iat[i] = True
        else:
            if c > peak_close:
                peak_close = c

            if not valid_vals[i]:
                continue

            trail_level = peak_close - trail_atr * atr_vals[i]
            hard_stop_level = sma_stop_vals[i]

            if c < trail_level or c < hard_stop_level:
                exits.iat[i] = True
                in_position = False
                peak_close = -np.inf

    return entries, exits