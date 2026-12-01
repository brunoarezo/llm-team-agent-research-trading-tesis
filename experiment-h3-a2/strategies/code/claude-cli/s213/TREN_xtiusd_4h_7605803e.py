import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast_len": (5, 25, "int"),
    "ma_long_len": (40, 150, "int"),
    "slope_n": (5, 30, "int"),
    "pullback_n": (3, 20, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, ma_fast_len, ma_long_len, slope_n, pullback_n, exit_n):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    ma_fast = close.rolling(ma_fast_len).mean()
    ma_long = close.rolling(ma_long_len).mean()

    # pendiente de la media larga: valor actual vs valor hace slope_n barras
    ma_long_slope = ma_long - ma_long.shift(slope_n)

    # máximo reciente de cierre (sin incluir la barra actual) para medir el retroceso
    recent_close_max = close.shift(1).rolling(pullback_n).max()

    # mínimo de canal (Donchian) de las últimas exit_n barras, sin incluir la barra actual
    donchian_low = low.shift(1).rolling(exit_n).min()

    bullish_bar = (close > open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_long"] = ma_long
    out["ma_long_slope"] = ma_long_slope
    out["recent_close_max"] = recent_close_max
    out["donchian_low"] = donchian_low
    out["bullish_bar"] = bullish_bar
    return out


def generate_signals(df, ma_fast_len, ma_long_len, slope_n, pullback_n, exit_n):
    ind = indicators(df, ma_fast_len, ma_long_len, slope_n, pullback_n, exit_n)
    close = df["close"]
    open_ = df["open"]

    ma_fast = ind["ma_fast"]
    ma_long = ind["ma_long"]
    ma_long_slope = ind["ma_long_slope"]
    recent_close_max = ind["recent_close_max"]
    donchian_low = ind["donchian_low"]

    trend_up = (close > ma_long) & (ma_long_slope > 0)
    shallow_pullback = (close < recent_close_max) & (close > ma_fast)
    bullish_close = close > open_

    entries = trend_up & shallow_pullback & bullish_close
    entries = entries.fillna(False)

    exit_channel_break = close < donchian_low
    exit_below_ma_long = close < ma_long
    exits = exit_channel_break | exit_below_ma_long
    exits = exits.fillna(False)

    return entries, exits