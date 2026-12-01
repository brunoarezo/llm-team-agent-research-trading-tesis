import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 80, "int"),
    "n_filtro": (60, 200, "int"),
    "n_salida": (5, 30, "int"),
    "max_barras": (20, 200, "int"),
}


def indicators(df, n_entrada, n_filtro, n_salida, max_barras):
    close = df["close"]

    canal_alto_entrada = close.shift(1).rolling(window=n_entrada).max()
    media_filtro = close.rolling(window=n_filtro).mean()
    canal_bajo_salida = close.shift(1).rolling(window=n_salida).min()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["media_filtro"] = media_filtro
    out["canal_bajo_salida"] = canal_bajo_salida
    out["close"] = close
    return out


def generate_signals(df, n_entrada, n_filtro, n_salida, max_barras):
    ind = indicators(df, n_entrada, n_filtro, n_salida, max_barras)
    close = df["close"]

    ruptura_alcista = close > ind["canal_alto_entrada"]
    tendencia_alcista = close > ind["media_filtro"]
    entries = (ruptura_alcista & tendencia_alcista).fillna(False)

    ruptura_bajista = (close < ind["canal_bajo_salida"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    ruptura_bajista_arr = ruptura_bajista.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if ruptura_bajista_arr[i] or barras_en_posicion >= max_barras:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entries_arr[i] and not exits_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits