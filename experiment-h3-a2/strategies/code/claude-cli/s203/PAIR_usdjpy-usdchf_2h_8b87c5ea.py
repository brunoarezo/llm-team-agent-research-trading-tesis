import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "vol_min": (0.0005, 0.02, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b

    media = ratio.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = ratio.rolling(window=ventana, min_periods=ventana).std().shift(1)
    ratio_prev = ratio.shift(1)

    z = (ratio_prev - media) / desv

    vol_rel = desv / media

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["ratio_prev"] = ratio_prev
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_rel"] = vol_rel

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max)

    z = ind["z"]
    vol_rel = ind["vol_rel"]

    valid = z.notna() & vol_rel.notna()
    rango_ok = vol_rel > vol_min

    entradas_largo = valid & rango_ok & (z < -umbral_z_entrada)
    entradas_corto = valid & rango_ok & (z > umbral_z_entrada)

    salidas_por_z = valid & (z.abs() < umbral_z_salida)

    n = len(z)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_z_arr = salidas_por_z.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                continue

        if posicion == -1:
            barras_en_pos += 1
            if salidas_z_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                continue

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    entradas_largo_final = pd.Series(entradas_largo_arr, index=z.index) & (
        pd.Series([True] * n, index=z.index)
    )
    entradas_corto_final = pd.Series(entradas_corto_arr, index=z.index)

    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    entradas_largo_final = entradas_largo_final & ~entradas_corto_final
    entradas_corto_final = entradas_corto_final & ~entradas_largo_final

    entradas_largo_final = entradas_largo_final.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto_final = entradas_corto_final.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto