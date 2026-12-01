import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "rango_mult": (1.1, 2.5, "float"),
    "tend_n": (50, 200, "int"),
    "exit_n": (3, 20, "int"),
}


def indicators(df, donchian_n, atr_n, rango_mult, tend_n, exit_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de ruptura: máximo de los close de las últimas donchian_n barras
    # cerradas, EXCLUYENDO la barra actual (shift(1) antes del rolling).
    donchian_high = close.shift(1).rolling(donchian_n).max()

    # Rango verdadero y su media móvil hasta t-1 (excluye la barra actual).
    true_range = high - low
    atr = true_range.shift(1).rolling(atr_n).mean()

    # Tendencia dominante: media móvil larga del close, incluye la barra actual
    # (no usa información futura, close[t] ya es conocido al cerrar t).
    tend_ma = close.rolling(tend_n).mean()

    # Canal de salida (trailing): mínimo de los close de las últimas exit_n
    # barras cerradas, excluyendo la barra actual.
    exit_low = close.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["true_range"] = true_range
    out["atr"] = atr
    out["tend_ma"] = tend_ma
    out["exit_low"] = exit_low
    out["range_expansion"] = true_range / atr
    return out


def generate_signals(df, donchian_n, atr_n, rango_mult, tend_n, exit_n):
    ind = indicators(df, donchian_n, atr_n, rango_mult, tend_n, exit_n)
    close = df["close"]

    cond_breakout = close > ind["donchian_high"]
    cond_expansion = ind["true_range"] > (rango_mult * ind["atr"])
    cond_trend = close > ind["tend_ma"]

    entries = cond_breakout & cond_expansion & cond_trend
    entries = entries.fillna(False)

    exits = close < ind["exit_low"]
    exits = exits.fillna(False)

    return entries, exits