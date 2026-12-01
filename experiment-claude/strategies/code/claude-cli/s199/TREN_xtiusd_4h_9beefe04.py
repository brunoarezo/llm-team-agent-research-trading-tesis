import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "ma_n": (20, 120, "int"),
    "salida_n": (5, 40, "int"),
}


def indicators(df, donchian_n, ma_n, salida_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las donchian_n barras previas, excluyendo la barra actual.
    donchian_high = high.rolling(window=donchian_n, min_periods=donchian_n).max().shift(1)

    # Media móvil simple larga y su pendiente frente a ma_n/4 barras atrás.
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    slope_lookback = max(1, ma_n // 4)
    ma_slope = ma - ma.shift(slope_lookback)

    # Mínimo de las salida_n barras previas, excluyendo la barra actual.
    salida_low = low.rolling(window=salida_n, min_periods=salida_n).min().shift(1)

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "ma": ma,
            "ma_slope": ma_slope,
            "salida_low": salida_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, ma_n, salida_n):
    ind = indicators(df, donchian_n, ma_n, salida_n)
    close = df["close"]

    entries = (close > ind["donchian_high"]) & (ind["ma_slope"] > 0)
    exits = (close < ind["salida_low"]) | (close < ind["ma"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits