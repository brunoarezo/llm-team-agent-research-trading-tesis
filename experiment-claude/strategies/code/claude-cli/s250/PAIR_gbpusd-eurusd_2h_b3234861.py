import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_n": (10, 100, "int"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, vol_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ratio = log_a - log_b

    media = ratio.rolling(window=z_n, min_periods=z_n).mean()
    desviacion = ratio.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    z = (ratio - media) / desviacion.replace(0.0, np.nan)

    ret_ratio = ratio.diff()
    vol_real = ret_ratio.rolling(window=vol_n, min_periods=vol_n).std(ddof=0)
    vol_mediana = vol_real.rolling(window=250, min_periods=250).median()

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_real"] = vol_real
    out["vol_mediana"] = vol_mediana
    out["vol_suficiente"] = vol_real > vol_mediana
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, vol_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, vol_n, hold_max)
    z = ind["z"]
    vol_suf = ind["vol_suficiente"].fillna(False)

    valido = z.notna()

    entradas_largo = valido & vol_suf & (z < -z_in)
    entradas_corto = valido & vol_suf & (z > z_in)
    condicion_salida = valido & (z.abs() < z_out)

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_arr = z.values
    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values
    condicion_salida_arr = condicion_salida.values
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if condicion_salida_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if condicion_salida_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                entradas_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                entradas_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_final, index=z.index)
    entradas_corto = pd.Series(entradas_corto_final, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto