import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 250, "int"),
    "umbral_z": (1.2, 3.0, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "stop_z": (2.8, 5.0, "float"),
    "hold_max": (15, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, salida_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    ventana_larga = ventana * 4
    mediana_desv_larga = desv.rolling(ventana_larga, min_periods=ventana_larga).median()
    filtro_dispersion = desv > mediana_desv_larga

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv_larga"] = mediana_desv_larga
    out["filtro_dispersion"] = filtro_dispersion

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, stop_z, hold_max)
    z = ind["z"]
    filtro = ind["filtro_dispersion"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy(dtype=bool)
    valid = ~np.isnan(z_vals)

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        fi = filtro_vals[i]

        if posicion == 0:
            if fi and zi < -umbral_z:
                entradas_largo_np[i] = True
                posicion = 1
                barras_en_pos = 0
            elif fi and zi > umbral_z:
                entradas_corto_np[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < salida_z or zi < -stop_z or barras_en_pos >= hold_max:
                salidas_largo_np[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < salida_z or zi > stop_z or barras_en_pos >= hold_max:
                salidas_corto_np[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto