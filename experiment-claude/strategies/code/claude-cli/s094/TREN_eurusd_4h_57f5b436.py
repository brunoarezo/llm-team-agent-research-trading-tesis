import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (60, 200, "int"),
    "trend_n": (20, 100, "int"),
    "slope_lag": (5, 30, "int"),
    "fast_n": (10, 50, "int"),
}


def indicators(df, donchian_n, trend_n, slope_lag, fast_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal largo (Donchian) calculado solo con barras previas ya cerradas
    donchian_high = high.rolling(donchian_n).max().shift(1)

    # Canal corto de salida, proporcional al canal largo (donchian_n / 3)
    exit_n = max(2, donchian_n // 3)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)

    # Media de tendencia y su valor slope_lag barras atrás, para medir pendiente
    trend_sma = close.rolling(trend_n).mean()
    trend_sma_lag = trend_sma.shift(slope_lag)

    # Media rápida usada como gatillo de salida
    fast_sma = close.rolling(fast_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_sma"] = trend_sma
    out["trend_sma_lag"] = trend_sma_lag
    out["fast_sma"] = fast_sma
    return out


def generate_signals(df, donchian_n, trend_n, slope_lag, fast_n):
    ind = indicators(df, donchian_n, trend_n, slope_lag, fast_n)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    above_trend = close > ind["trend_sma"]
    trend_rising = ind["trend_sma"] > ind["trend_sma_lag"]

    entries = breakout_up & above_trend & trend_rising

    below_fast = close < ind["fast_sma"]
    channel_break_down = close < ind["donchian_low_exit"]

    exits = below_fast | channel_break_down

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits