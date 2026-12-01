import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "ventana_filtro": (50, 500, "int"),
    "hold_max": (12, 200, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / sigma.replace(0.0, np.nan)
    return spread, media, sigma, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_filtro, hold_max):
    spread, media, sigma, z = _spread_zscore(df_a, df_b, ventana)
    sigma_mediana = sigma.rolling(window=ventana_filtro, min_periods=ventana_filtro).median()
    filtro_ok = sigma > sigma_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["sigma_spread"] = sigma
    out["zscore"] = z
    out["sigma_mediana"] = sigma_mediana
    out["filtro_ok"] = filtro_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_filtro, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_filtro, hold_max)
    z = ind["zscore"]
    filtro_ok = ind["filtro_ok"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    filtro_vals = filtro_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        if posicion == 0:
            if filtro_vals[i] and zi < -umbral_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif filtro_vals[i] and zi > umbral_entrada:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) < umbral_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto