import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 40, "int"),
    "ma_n": (20, 100, "int"),
    "salida_n": (5, 20, "int"),
}


def indicators(df, don_n, ma_n, salida_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal Donchian de entrada: máximo de las don_n barras ANTERIORES
    # (shift(1) excluye la barra actual, sin usar información futura).
    upper_channel = high.rolling(window=don_n, min_periods=don_n).max().shift(1)

    # El canal de salida debe ser más corto que el de entrada para que
    # corte antes de que la entrada pueda confirmar. Se acota de forma
    # determinista con don_n, sin introducir un parámetro nuevo.
    exit_n = int(salida_n)
    if exit_n >= don_n:
        exit_n = don_n - 1
    if exit_n < 1:
        exit_n = 1

    lower_channel = low.rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    # Media móvil estructural: filtra que la ruptura vaya a favor de la
    # pendiente, no en contra.
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["sma"] = sma
    out["exit_n_effective"] = float(exit_n)
    return out


def generate_signals(df, don_n, ma_n, salida_n):
    ind = indicators(df, don_n, ma_n, salida_n)
    close = df["close"]

    entries = (close > ind["upper_channel"]) & (close > ind["sma"])
    exits = close < ind["lower_channel"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits