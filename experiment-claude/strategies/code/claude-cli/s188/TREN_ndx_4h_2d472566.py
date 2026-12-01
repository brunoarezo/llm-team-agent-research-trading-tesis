import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (100, 300, "int"),
    "ma_corta": (10, 50, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_larga, ma_corta, k, hold_max):
    close = df["close"]

    media_larga = close.rolling(ma_larga).mean()
    media_corta = close.rolling(ma_corta).mean()
    desviacion = close.rolling(ma_corta).std()
    banda_inferior = media_corta - k * desviacion

    out = pd.DataFrame(index=df.index)
    out["media_larga"] = media_larga
    out["media_corta"] = media_corta
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    return out


def generate_signals(df, ma_larga, ma_corta, k, hold_max):
    ind = indicators(df, ma_larga, ma_corta, k, hold_max)
    close = df["close"]

    regimen_alcista = close > ind["media_larga"]
    condicion_retroceso = regimen_alcista & (close < ind["banda_inferior"])
    condicion_prev = condicion_retroceso.shift(1).fillna(False)
    entradas_raw = (condicion_retroceso & (~condicion_prev)).fillna(False)

    n = len(df)
    close_vals = close.values
    media_corta_vals = ind["media_corta"].values
    entradas_raw_vals = entradas_raw.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            media_ok = not np.isnan(media_corta_vals[i])
            salir_por_media = media_ok and close_vals[i] > media_corta_vals[i]
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_media or salir_por_tiempo:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_raw_vals[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits