import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "k_reg": (1.2, 4.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_n, umbral_z, k_reg, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    desv = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - media) / desv

    desv_mediana = desv.rolling(window=250, min_periods=z_n).median()
    regimen_valido = desv < (k_reg * desv_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["regimen_valido"] = regimen_valido
    return out


def generate_signals(df_a, df_b, z_n, umbral_z, k_reg, hold_max):
    ind = indicators(df_a, df_b, z_n, umbral_z, k_reg, hold_max)
    z = ind["z"]
    regimen_valido = ind["regimen_valido"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_prev = z.shift(1)

    cond_largo = (z < -umbral_z) & regimen_valido & z.notna()
    cond_corto = (z > umbral_z) & regimen_valido & z.notna()

    cruce_a_cero_desde_abajo = (z_prev < 0) & (z >= 0)
    cruce_a_cero_desde_arriba = (z_prev > 0) & (z <= 0)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    cond_largo_vals = cond_largo.to_numpy()
    cond_corto_vals = cond_corto.to_numpy()
    cruce_abajo_vals = cruce_a_cero_desde_abajo.to_numpy()
    cruce_arriba_vals = cruce_a_cero_desde_arriba.to_numpy()

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if cond_largo_vals[i]:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_vals[i]:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if cruce_abajo_vals[i] or barras_en_pos >= hold_max:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cruce_arriba_vals[i] or barras_en_pos >= hold_max:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=z.index)
    salidas_largo = pd.Series(salidas_largo_vals, index=z.index)
    entradas_corto = pd.Series(entradas_corto_vals, index=z.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto