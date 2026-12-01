import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dc_n": (10, 60, "int"),
    "ma_fast": (5, 40, "int"),
    "ma_slow": (20, 100, "int"),
    "dc_out": (5, 40, "int"),
}


def indicators(df, dc_n, ma_fast, ma_slow, dc_out):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(dc_n).max().shift(1)
    donchian_low_out = low.rolling(dc_out).min().shift(1)

    ma_f = close.rolling(ma_fast).mean()
    ma_s = close.rolling(ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_out"] = donchian_low_out
    out["ma_fast"] = ma_f
    out["ma_slow"] = ma_s
    out["ma_diff"] = ma_f - ma_s
    return out


def generate_signals(df, dc_n, ma_fast, ma_slow, dc_out):
    ind = indicators(df, dc_n, ma_fast, ma_slow, dc_out)
    close = df["close"]

    ma_f = ind["ma_fast"]
    ma_s = ind["ma_slow"]
    ma_f_prev = ma_f.shift(1)
    ma_s_prev = ma_s.shift(1)

    breakout_up = close > ind["donchian_high"]
    trend_up = ma_f > ma_s

    entries = breakout_up & trend_up
    entries = entries.fillna(False)

    breakdown = close < ind["donchian_low_out"]
    cross_down = (ma_f_prev >= ma_s_prev) & (ma_f < ma_s)

    exits = breakdown | cross_down
    exits = exits.fillna(False)

    return entries, exits