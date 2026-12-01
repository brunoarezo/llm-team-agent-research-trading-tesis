import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_len": (24, 72, "int"),
    "tendencia_len": (100, 800, "int"),
    "max_hold": (20, 160, "int"),
}


def indicators(df, canal_len, tendencia_len, max_hold):
    close = df["close"]

    canal_max = close.rolling(canal_len).max()
    canal_min = close.rolling(canal_len).min()
    canal_mid = (canal_max + canal_min) / 2.0
    tendencia_sma = close.rolling(tendencia_len).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min"] = canal_min
    out["canal_mid"] = canal_mid
    out["tendencia_sma"] = tendencia_sma
    return out


def generate_signals(df, canal_len, tendencia_len, max_hold):
    close = df["close"]

    ind = indicators(df, canal_len, tendencia_len, max_hold)
    canal_max = ind["canal_max"]
    canal_mid = ind["canal_mid"]
    tendencia_sma = ind["tendencia_sma"]

    ruptura = close >= canal_max
    sobre_tendencia = close > tendencia_sma
    entrada_candidata = (ruptura & sobre_tendencia).fillna(False)

    salida_canal_candidata = (close < canal_mid).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    entrada_arr = entrada_candidata.to_numpy()
    salida_arr = salida_canal_candidata.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_arr[i] or barras_en_posicion >= max_hold:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entrada_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits