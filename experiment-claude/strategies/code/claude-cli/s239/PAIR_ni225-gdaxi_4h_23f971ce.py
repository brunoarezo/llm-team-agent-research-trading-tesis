import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    cum_a = ret_a.rolling(window=ventana, min_periods=ventana).sum()
    cum_b = ret_b.rolling(window=ventana, min_periods=ventana).sum()

    idx = cum_a.index.intersection(cum_b.index)
    cum_a = cum_a.reindex(idx)
    cum_b = cum_b.reindex(idx)

    spread = cum_a - cum_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    return spread, media, desviacion, zscore


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, desviacion, zscore = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=zscore.index)
    out["cum_ret_a"] = np.log(df_a["close"] / df_a["close"].shift(1)).rolling(
        window=ventana, min_periods=ventana
    ).sum().reindex(out.index)
    out["cum_ret_b"] = np.log(df_b["close"] / df_b["close"].shift(1)).rolling(
        window=ventana, min_periods=ventana
    ).sum().reindex(out.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    _, _, _, zscore = _spread_zscore(df_a, df_b, ventana)

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    z_vals = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            continue

        if posicion == 0:
            if z < -umbral_entrada:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif z > umbral_entrada:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if abs(z) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(z) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=zscore.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=zscore.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=zscore.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=zscore.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto