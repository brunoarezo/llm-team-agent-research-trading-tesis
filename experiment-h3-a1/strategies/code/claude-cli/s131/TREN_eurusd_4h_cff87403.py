import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_in": (10, 60, "int"),
    "don_out": (5, 40, "int"),
    "slope_n": (20, 120, "int"),
}


def indicators(df, don_in, don_out, slope_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian de entrada (ruptura alcista), excluyendo la barra actual
    donchian_upper = high.rolling(window=don_in, min_periods=don_in).max().shift(1)

    # Canal de Donchian de salida (ruptura bajista), excluyendo la barra actual
    donchian_lower = low.rolling(window=don_out, min_periods=don_out).min().shift(1)

    # Media móvil larga y su valor rezagado slope_n/2 barras atrás
    ma_slope = close.rolling(window=slope_n, min_periods=slope_n).mean()
    lag = max(1, slope_n // 2)
    ma_slope_lag = ma_slope.shift(lag)
    slope_diff = ma_slope - ma_slope_lag

    out = pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "donchian_lower": donchian_lower,
            "ma_slope": ma_slope,
            "ma_slope_lag": ma_slope_lag,
            "slope_diff": slope_diff,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_in, don_out, slope_n):
    ind = indicators(df, don_in, don_out, slope_n)
    close = df["close"]

    slope_positive = ind["slope_diff"] > 0
    slope_negative = ind["slope_diff"] < 0

    breakout_up = close > ind["donchian_upper"]
    breakdown_down = close < ind["donchian_lower"]

    entries = (breakout_up & slope_positive).fillna(False)
    exits = (breakdown_down | slope_negative).fillna(False)

    return entries, exits