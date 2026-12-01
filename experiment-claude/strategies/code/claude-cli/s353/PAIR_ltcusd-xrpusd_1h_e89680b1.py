import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_min": (0.001, 0.05, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    media = s.rolling(ventana).mean().shift(1)
    desv = s.rolling(ventana).std().shift(1)
    z = (s - media) / desv
    return s, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_min, hold_max):
    s, media, desv, z = _spread_zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index.copy())
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_min, hold_max):
    s, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy(copy=True)
    desv_vals = desv.to_numpy(copy=True)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    estado = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        di = desv_vals[i]

        if np.isnan(zi) or np.isnan(di):
            continue

        vol_ok = di > vol_min

        if estado == 0:
            if vol_ok and zi < -umbral_entrada:
                entradas_largo_arr[i] = True
                estado = 1
                barras_en_posicion = 0
            elif vol_ok and zi > umbral_entrada:
                entradas_corto_arr[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                estado = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto