import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ancla": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _zscore(df_a, df_b, n_ancla):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    media = log_ratio.rolling(window=n_ancla, min_periods=n_ancla).mean()
    desv = log_ratio.rolling(window=n_ancla, min_periods=n_ancla).std()
    z = (log_ratio - media) / desv
    return log_ratio, media, desv, z


def indicators(df_a, df_b, n_ancla, z_entrada, z_salida, hold_max):
    log_ratio, media, desv, z = _zscore(df_a, df_b, n_ancla)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = z
    out["zscore_prev"] = z.shift(1)
    return out


def generate_signals(df_a, df_b, n_ancla, z_entrada, z_salida, hold_max):
    _, _, _, z = _zscore(df_a, df_b, n_ancla)
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy(copy=True)
    z_prev_vals = z_prev.to_numpy(copy=True)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]
        zp = z_prev_vals[i]

        if np.isnan(zv) or np.isnan(zp):
            continue

        if posicion == 0:
            cruce_abajo = (zp >= -z_entrada) and (zv < -z_entrada)
            cruce_arriba = (zp <= z_entrada) and (zv > z_entrada)

            if cruce_abajo and not cruce_arriba:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_arriba and not cruce_abajo:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zv) < z_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto