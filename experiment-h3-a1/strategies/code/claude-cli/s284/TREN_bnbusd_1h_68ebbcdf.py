import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 100, "int"),
    "ma_fast": (5, 30, "int"),
    "ma_slow": (30, 120, "int"),
    "trail_n": (10, 60, "int"),
}


def indicators(df, donchian_n, ma_fast, ma_slow, trail_n):
    close = df["close"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    donchian_low_trail = close.shift(1).rolling(trail_n).min()

    ma_fast_series = close.rolling(ma_fast).mean()
    ma_slow_series = close.rolling(ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_trail"] = donchian_low_trail
    out["ma_fast"] = ma_fast_series
    out["ma_slow"] = ma_slow_series
    out["ma_diff"] = ma_fast_series - ma_slow_series
    return out


def generate_signals(df, donchian_n, ma_fast, ma_slow, trail_n):
    ind = indicators(df, donchian_n, ma_fast, ma_slow, trail_n)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    trend_up = ind["ma_fast"] > ind["ma_slow"]

    entries = breakout & trend_up

    trail_stop = close < ind["donchian_low_trail"]
    ma_cross_down = ind["ma_fast"] < ind["ma_slow"]

    exits = trail_stop | ma_cross_down

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits