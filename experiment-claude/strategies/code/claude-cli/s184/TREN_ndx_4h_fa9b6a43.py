import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 60, "int"),
    "n_salida": (5, 30, "int"),
    "ma_n": (10, 100, "int"),
    "max_barras": (10, 200, "int"),
}


def indicators(df, n_entrada, n_salida, ma_n, max_barras):
    close = df["close"]

    canal_alto_entrada = df["high"].shift(1).rolling(window=n_entrada).max()
    canal_bajo_salida = df["low"].shift(1).rolling(window=n_salida).min()
    media_movil = close.rolling(window=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["canal_bajo_salida"] = canal_bajo_salida
    out["media_movil"] = media_movil
    out["distancia_ruptura"] = close - canal_alto_entrada
    out["distancia_trailing"] = close - canal_bajo_salida

    return out


def generate_signals(df, n_entrada, n_salida, ma_n, max_barras):
    close = df["close"]
    ind = indicators(df, n_entrada, n_salida, ma_n, max_barras)

    ruptura_alcista = close > ind["canal_alto_entrada"]
    sobre_media = close > ind["media_movil"]
    entries = (ruptura_alcista & sobre_media).fillna(False)

    ruptura_bajista = (close < ind["canal_bajo_salida"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    barras_en_posicion = 0
    en_posicion = False

    entries_vals = entries.values
    salida_canal_vals = ruptura_bajista.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_tiempo = barras_en_posicion >= max_barras
            if salida_canal_vals[i] or salida_tiempo:
                exits_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entries_vals[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits