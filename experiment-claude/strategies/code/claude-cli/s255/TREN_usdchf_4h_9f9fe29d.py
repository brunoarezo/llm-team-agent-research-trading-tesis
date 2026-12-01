import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel_n": (10, 60, "int"),
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 80, "int"),
    "slope_n": (3, 20, "int"),
}


def indicators(df, channel_n, ma_fast, ma_slow, slope_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de precios calculado sobre barras PREVIAS (excluye la barra actual)
    channel_high = high.shift(1).rolling(window=channel_n, min_periods=channel_n).max()
    channel_low = low.shift(1).rolling(window=channel_n, min_periods=channel_n).min()

    ma_fast_series = close.rolling(window=ma_fast, min_periods=ma_fast).mean()
    ma_slow_series = close.rolling(window=ma_slow, min_periods=ma_slow).mean()

    # Pendiente de la media lenta: diferencia sobre las últimas slope_n barras
    ma_slow_slope = ma_slow_series - ma_slow_series.shift(slope_n)

    out = pd.DataFrame(index=df.index)
    out["channel_high"] = channel_high
    out["channel_low"] = channel_low
    out["ma_fast"] = ma_fast_series
    out["ma_slow"] = ma_slow_series
    out["ma_slow_slope"] = ma_slow_slope

    return out


def generate_signals(df, channel_n, ma_fast, ma_slow, slope_n):
    close = df["close"]

    ind = indicators(df, channel_n, ma_fast, ma_slow, slope_n)

    breakout_up = close > ind["channel_high"]
    trend_up = ind["ma_fast"] > ind["ma_slow"]
    slope_positive = ind["ma_slow_slope"] > 0

    entries = breakout_up & trend_up & slope_positive
    entries = entries.fillna(False)

    exit_ma = close < ind["ma_fast"]
    exit_channel = close < ind["channel_low"]

    exits = exit_ma | exit_channel
    exits = exits.fillna(False)

    return entries, exits