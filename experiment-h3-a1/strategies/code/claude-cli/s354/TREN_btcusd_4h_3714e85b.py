import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal": (20, 80, "int"),
    "ma_largo": (50, 200, "int"),
    "canal_salida": (10, 40, "int"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, canal, ma_largo, canal_salida, hold_max):
    close = df["close"]

    canal_max_prev = close.shift(1).rolling(canal).max()
    canal_min_prev = close.shift(1).rolling(canal_salida).min()

    ma_largo_serie = close.rolling(ma_largo).mean()
    lag = max(ma_largo // 4, 1)
    ma_largo_lag = ma_largo_serie.shift(lag)
    ma_pendiente = ma_largo_serie - ma_largo_lag

    out = pd.DataFrame(index=df.index)
    out["canal_max_prev"] = canal_max_prev
    out["canal_min_prev"] = canal_min_prev
    out["ma_largo"] = ma_largo_serie
    out["ma_largo_lag"] = ma_largo_lag
    out["ma_pendiente"] = ma_pendiente
    return out


def generate_signals(df, canal, ma_largo, canal_salida, hold_max):
    close = df["close"]
    ind = indicators(df, canal, ma_largo, canal_salida, hold_max)

    ruptura_alcista = close > ind["canal_max_prev"]
    sobre_media = close > ind["ma_largo"]
    pendiente_positiva = ind["ma_pendiente"] > 0

    entries = (ruptura_alcista & sobre_media & pendiente_positiva).fillna(False)

    salida_canal = close < ind["canal_min_prev"]
    salida_media = close < ind["ma_largo"]
    salida_base = (salida_canal | salida_media).fillna(False)

    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_base_arr = salida_base.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if salida_base_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits