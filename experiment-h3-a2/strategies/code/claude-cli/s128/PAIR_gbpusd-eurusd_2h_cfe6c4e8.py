import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "ventana_vol": (250, 750, "int"),
    "hold_max": (10, 80, "int"),
}


def _log_ratio(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    idx = close_a.index.union(close_b.index)
    close_a = close_a.reindex(idx).ffill()
    close_b = close_b.reindex(idx).ffill()
    return np.log(close_a) - np.log(close_b)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_vol, hold_max):
    r = _log_ratio(df_a, df_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desviacion

    desv_mediana = desviacion.rolling(window=ventana_vol, min_periods=ventana_vol).median()
    filtro_volatilidad = desviacion > desv_mediana

    out = pd.DataFrame(index=r.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["filtro_volatilidad"] = filtro_volatilidad
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_vol, hold_max)
    z = ind["z"]
    filtro = ind["filtro_volatilidad"].fillna(False)
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if fi and zi < -umbral_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fi and zi > umbral_entrada:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto