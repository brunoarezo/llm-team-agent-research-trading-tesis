import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (20, 120, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal alto de N barras, excluyendo la barra actual (usa solo cierres pasados ya definidos: high hasta t-1)
    donchian_high = high.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()

    # Canal bajo de exit_n barras para la salida, excluyendo la barra actual
    donchian_low_exit = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    # Media móvil larga de tendencia, calculada con datos hasta la barra actual (cierre ya conocido)
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    half = max(int(trend_n // 2), 1)
    trend_ma_prev = trend_ma.shift(half)
    trend_slope = trend_ma - trend_ma_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["trend_ma"] = trend_ma
    out["trend_slope"] = trend_slope
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, hold_max):
    close = df["close"]
    ind = indicators(df, donchian_n, trend_n, exit_n, hold_max)

    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    trend_ma = ind["trend_ma"]
    trend_slope = ind["trend_slope"]

    breakout = close > donchian_high
    uptrend = (close > trend_ma) & (trend_slope > 0)

    entries_raw = (breakout & uptrend).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    exit_break = (close < donchian_low_exit).fillna(False).values
    entries_raw_vals = entries_raw.values

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_break[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits