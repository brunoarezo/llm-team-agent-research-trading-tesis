import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_entrada": (30, 90, "int"),
    "canal_salida": (10, 40, "int"),
    "ventana_filtro": (50, 150, "int"),
    "pendiente_lookback": (10, 40, "int"),
}


def indicators(df, canal_entrada, canal_salida, ventana_filtro, pendiente_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high_entrada = high.rolling(canal_entrada).max().shift(1)
    donchian_low_salida = low.rolling(canal_salida).min().shift(1)

    filtro = close.rolling(ventana_filtro).mean()
    filtro_prev = filtro.shift(pendiente_lookback)
    filtro_pendiente = filtro - filtro_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entrada"] = donchian_high_entrada
    out["donchian_low_salida"] = donchian_low_salida
    out["filtro"] = filtro
    out["filtro_prev"] = filtro_prev
    out["filtro_pendiente"] = filtro_pendiente
    return out


def generate_signals(df, canal_entrada, canal_salida, ventana_filtro, pendiente_lookback):
    ind = indicators(df, canal_entrada, canal_salida, ventana_filtro, pendiente_lookback)
    close = df["close"]

    entries = (close > ind["donchian_high_entrada"]) & (ind["filtro_pendiente"] > 0)
    exits = (close < ind["donchian_low_salida"]) | (close < ind["filtro"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits