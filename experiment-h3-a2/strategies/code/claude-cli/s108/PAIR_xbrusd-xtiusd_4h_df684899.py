import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 500, "int"),
    "p_bajo": (5.0, 30.0, "float"),
    "p_alto": (70.0, 95.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback, p_bajo, p_alto, hold_max):
    d = df_a["close"] - df_b["close"]

    umbral_bajo = d.rolling(window=lookback, min_periods=lookback).quantile(p_bajo / 100.0)
    umbral_alto = d.rolling(window=lookback, min_periods=lookback).quantile(p_alto / 100.0)
    mediana = d.rolling(window=lookback, min_periods=lookback).quantile(0.5)

    out = pd.DataFrame(index=d.index)
    out["d"] = d
    out["umbral_bajo"] = umbral_bajo
    out["umbral_alto"] = umbral_alto
    out["mediana"] = mediana
    out["barato"] = d < umbral_bajo
    out["caro"] = d > umbral_alto

    return out


def generate_signals(df_a, df_b, lookback, p_bajo, p_alto, hold_max):
    ind = indicators(df_a, df_b, lookback, p_bajo, p_alto, hold_max)
    d = ind["d"]
    mediana = ind["mediana"]
    barato = ind["barato"].fillna(False)
    caro = ind["caro"].fillna(False)

    n = len(d)
    entradas_largo = pd.Series(False, index=d.index)
    salidas_largo = pd.Series(False, index=d.index)
    entradas_corto = pd.Series(False, index=d.index)
    salidas_corto = pd.Series(False, index=d.index)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    d_vals = d.values
    med_vals = mediana.values
    barato_vals = barato.values
    caro_vals = caro.values

    for i in range(n):
        if np.isnan(d_vals[i]) or np.isnan(med_vals[i]):
            continue

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            cruzo_mediana = d_vals[i] >= med_vals[i]
            if cruzo_mediana or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruzo_mediana = d_vals[i] <= med_vals[i]
            if cruzo_mediana or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto