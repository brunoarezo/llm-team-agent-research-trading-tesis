import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "umbral_z": (0.5, 2.5, "float"),
    "z_salida": (0.1, 0.6, "float"),
    "hold_max": (10, 50, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    # Cociente logaritmico sp500/gdaxi, calculado barra a barra con datos ya
    # cerrados (sin desplazamientos hacia adelante).
    log_ratio = np.log(df_a["close"] / df_b["close"])

    media_movil = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv_std = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z_score = (log_ratio - media_movil) / desv_std

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media_movil": media_movil,
            "desv_std": desv_std,
            "z_score": z_score,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max)
    z = ind["z_score"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if not np.isfinite(zi):
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto