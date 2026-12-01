import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (10, 40, "int"),
    "donchian_exit": (5, 25, "int"),
    "ma_n": (20, 100, "int"),
    "vol_avg_n": (10, 30, "int"),
}


def indicators(df, donchian_n, donchian_exit, ma_n, vol_avg_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_upper = high.rolling(donchian_n).max().shift(1)
    donchian_lower = low.rolling(donchian_exit).min().shift(1)
    ma_close = close.rolling(ma_n).mean()
    vol_avg = volume.rolling(vol_avg_n).mean()

    vol_prev1 = volume.shift(1)
    vol_prev2 = volume.shift(2)
    vol_increasing = (volume > vol_prev1) & (vol_prev1 > vol_prev2)

    breakout = close > donchian_upper
    trend_filter = close > ma_close
    below_vol_avg = volume < vol_avg

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower"] = donchian_lower
    out["ma_close"] = ma_close
    out["vol_avg"] = vol_avg
    out["vol_increasing"] = vol_increasing.astype(float)
    out["breakout"] = breakout.astype(float)
    out["trend_filter"] = trend_filter.astype(float)
    out["below_vol_avg"] = below_vol_avg.astype(float)

    return out


def generate_signals(df, donchian_n, donchian_exit, ma_n, vol_avg_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_upper = high.rolling(donchian_n).max().shift(1)
    donchian_lower = low.rolling(donchian_exit).min().shift(1)
    ma_close = close.rolling(ma_n).mean()
    vol_avg = volume.rolling(vol_avg_n).mean()

    vol_prev1 = volume.shift(1)
    vol_prev2 = volume.shift(2)
    vol_increasing = (volume > vol_prev1) & (vol_prev1 > vol_prev2)

    breakout = close > donchian_upper
    trend_filter = close > ma_close

    entries = breakout & vol_increasing & trend_filter
    entries = entries.fillna(False)

    exit_breakdown = close < donchian_lower

    below_vol_avg = volume < vol_avg
    below_vol_avg_prev = below_vol_avg.shift(1)
    vol_fade_two_bars = below_vol_avg & below_vol_avg_prev

    exits = exit_breakdown | vol_fade_two_bars
    exits = exits.fillna(False)

    return entries, exits