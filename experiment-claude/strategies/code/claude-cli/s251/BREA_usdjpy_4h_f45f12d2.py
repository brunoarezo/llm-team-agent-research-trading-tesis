import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "ma_n": (50, 250, "int"),
    "slope_lag": (5, 40, "int"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, donchian_n, ma_n, slope_lag, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian de entrada: máximo de high de las donchian_n barras
    # ANTERIORES (excluye la barra actual mediante shift(1)).
    donchian_upper = high.rolling(donchian_n).max().shift(1)

    # Media móvil larga y su valor slope_lag barras atrás -> pendiente.
    ma = close.rolling(ma_n).mean()
    ma_lag = ma.shift(slope_lag)
    ma_slope = ma - ma_lag

    # Canal de Donchian de salida: mínimo de low de las exit_n barras
    # ANTERIORES (excluye la barra actual mediante shift(1)).
    donchian_lower = low.rolling(exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["ma"] = ma
    out["ma_lag"] = ma_lag
    out["ma_slope"] = ma_slope
    out["donchian_lower"] = donchian_lower
    return out


def generate_signals(df, donchian_n, ma_n, slope_lag, exit_n):
    ind = indicators(df, donchian_n, ma_n, slope_lag, exit_n)
    close = df["close"]

    entries = (close > ind["donchian_upper"]) & (ind["ma_slope"] > 0)
    exits = close < ind["donchian_lower"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits