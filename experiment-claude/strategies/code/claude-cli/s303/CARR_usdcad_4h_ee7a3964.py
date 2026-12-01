import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "ma_corto": (10, 50, "int"),
    "banda_k": (0.5, 3.0, "float"),
    "dev_ventana": (10, 50, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_largo, ma_corto, banda_k, dev_ventana, hold_max):
    close = df["close"]

    media_larga = close.rolling(window=ma_largo, min_periods=ma_largo).mean()
    media_corta = close.rolling(window=ma_corto, min_periods=ma_corto).mean()

    retornos_corto = media_corta.pct_change()
    desviacion = retornos_corto.rolling(window=dev_ventana, min_periods=dev_ventana).std()

    banda_inferior = media_corta - banda_k * desviacion * media_corta

    out = pd.DataFrame(index=df.index)
    out["media_larga"] = media_larga
    out["media_corta"] = media_corta
    out["retornos_corto"] = retornos_corto
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["deriva_positiva"] = close > media_larga
    out["retroceso"] = close < banda_inferior

    return out


def generate_signals(df, ma_largo, ma_corto, banda_k, dev_ventana, hold_max):
    close = df["close"]
    ind = indicators(df, ma_largo, ma_corto, banda_k, dev_ventana, hold_max)

    condicion_entrada = ind["deriva_positiva"] & ind["retroceso"]
    condicion_entrada = condicion_entrada.fillna(False)

    condicion_salida_media = (close > ind["media_corta"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_entrada_arr = condicion_entrada.to_numpy()
    cond_salida_arr = condicion_salida_media.to_numpy()

    for i in range(n):
        if not en_posicion:
            if cond_entrada_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if cond_salida_arr[i] or barras_en_posicion >= hold_max:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits