import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "ma_corto": (10, 40, "int"),
    "k_desv": (0.5, 3.0, "float"),
    "lookback_tendencia": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_largo, ma_corto, k_desv, lookback_tendencia, hold_max):
    close = df["close"]

    media_larga = close.rolling(window=ma_largo, min_periods=ma_largo).mean()
    media_larga_pasada = media_larga.shift(lookback_tendencia)
    tendencia_alcista = media_larga - media_larga_pasada

    media_corta = close.rolling(window=ma_corto, min_periods=ma_corto).mean()
    retornos = close.pct_change()
    desv_retornos = retornos.rolling(window=ma_corto, min_periods=ma_corto).std()

    banda_inferior = media_corta - k_desv * desv_retornos * media_corta

    out = pd.DataFrame(index=df.index)
    out["media_larga"] = media_larga
    out["media_larga_pasada"] = media_larga_pasada
    out["tendencia_alcista"] = tendencia_alcista
    out["media_corta"] = media_corta
    out["desv_retornos"] = desv_retornos
    out["banda_inferior"] = banda_inferior
    return out


def generate_signals(df, ma_largo, ma_corto, k_desv, lookback_tendencia, hold_max):
    ind = indicators(df, ma_largo, ma_corto, k_desv, lookback_tendencia, hold_max)
    close = df["close"]

    tendencia_ok = ind["tendencia_alcista"] > 0
    retroceso = close < ind["banda_inferior"]

    entradas_raw = (tendencia_ok & retroceso).fillna(False)

    salida_recuperacion = (close > ind["media_corta"]).fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_raw_vals = entradas_raw.to_numpy()
    salida_rec_vals = salida_recuperacion.to_numpy()

    entradas_vals = np.zeros(n, dtype=bool)
    salidas_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                entradas_vals[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_rec_vals[i] or barras_en_posicion >= hold_max:
                salidas_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_vals, index=df.index)
    salidas = pd.Series(salidas_vals, index=df.index)

    return entradas, salidas