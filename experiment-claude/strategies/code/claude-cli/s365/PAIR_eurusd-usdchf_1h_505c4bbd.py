import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "min_disloc": (0.0005, 0.02, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_disloc, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a + log_b
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desv
    disloc = (s - media).abs()

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["disloc"] = disloc
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_disloc, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_disloc, hold_max)
    z = ind["z"]
    disloc = ind["disloc"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = z.notna() & disloc.notna()

    cond_entrada_largo = valido & (z < -umbral_z_entrada) & (disloc > min_disloc)
    cond_entrada_corto = valido & (z > umbral_z_entrada) & (disloc > min_disloc)
    cond_salida_centro = valido & (z.abs() < umbral_z_salida)

    # Simulamos el estado barra a barra para controlar exclusividad y hold_max
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    disloc_vals = disloc.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        if posicion == 0:
            if z_vals[i] < -umbral_z_entrada and disloc_vals[i] > min_disloc:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z_vals[i] > umbral_z_entrada and disloc_vals[i] > min_disloc:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(z_vals[i]) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(z_vals[i]) < umbral_z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto