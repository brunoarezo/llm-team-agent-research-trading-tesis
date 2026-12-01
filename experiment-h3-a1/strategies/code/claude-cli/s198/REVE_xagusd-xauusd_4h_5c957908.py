import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (60, 200, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (20, 150, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media = r.rolling(window=z_n, min_periods=z_n).mean()
    desv = r.rolling(window=z_n, min_periods=z_n).std()
    z = (r - media) / desv

    ret_a = log_a.diff()
    vol_a = ret_a.rolling(window=z_n, min_periods=z_n).std()
    vol_med = vol_a.rolling(window=z_n * 3, min_periods=z_n * 3).median()
    regimen_activo = vol_a > vol_med

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_med"] = vol_med
    out["regimen_activo"] = regimen_activo
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, z_stop, hold_max)
    z = ind["z"]
    regimen = ind["regimen_activo"].fillna(False)

    valido = z.notna() & regimen

    entradas_largo = valido & (z < -z_in)
    entradas_corto = valido & (z > z_in)

    z_valido = z.notna()
    salidas_por_z_largo = z_valido & (z >= -z_out)
    salidas_por_z_corto = z_valido & (z <= z_out)
    salidas_por_stop = z_valido & (z.abs() > z_stop)

    n = len(df_a)
    idx = df_a.index

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_z_largo_arr = salidas_por_z_largo.to_numpy()
    salidas_z_corto_arr = salidas_por_z_corto.to_numpy()
    salidas_stop_arr = salidas_por_stop.to_numpy()

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            salir = salidas_z_largo_arr[i] or salidas_stop_arr[i] or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = salidas_z_corto_arr[i] or salidas_stop_arr[i] or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                entradas_largo_final[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                entradas_corto_final[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo_s = pd.Series(entradas_largo_final, index=idx)
    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    entradas_corto_s = pd.Series(entradas_corto_final, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s