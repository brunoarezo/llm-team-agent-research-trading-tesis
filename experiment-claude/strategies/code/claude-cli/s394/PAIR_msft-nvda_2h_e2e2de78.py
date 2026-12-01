import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 220, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 50, "int"),
    "max_deriva": (0.5, 3.0, "float"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max, max_deriva):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(ventana_z, min_periods=ventana_z).mean().shift(1)
    sigma = log_ratio.rolling(ventana_z, min_periods=ventana_z).std().shift(1)

    z = (log_ratio - media) / sigma

    media_pasada = media.shift(ventana_z)
    pendiente = media - media_pasada
    sin_deriva = pendiente.abs() < (max_deriva * sigma)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["pendiente"] = pendiente
    out["sin_deriva"] = sin_deriva

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max, max_deriva):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max, max_deriva)
    z = ind["z"]
    sin_deriva = ind["sin_deriva"].fillna(False)

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z) & sin_deriva & z_valido
    entradas_corto = (z > umbral_z) & sin_deriva & z_valido

    # Exclusividad estricta por construcción: umbral_z > 0, no puede z ser
    # simultaneamente < -umbral_z y > umbral_z.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    entrada_largo_arr = entradas_largo.to_numpy()
    entrada_corto_arr = entradas_corto.to_numpy()
    salida_largo_arr = np.zeros(n, dtype=bool)
    salida_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        z_ok = not math.isnan(zi) if zi is not None else False
        if not isinstance(zi, float):
            z_ok = False

        if posicion == 0:
            if entrada_largo_arr[i]:
                posicion = 1
                barras_en_posicion = 0
            elif entrada_corto_arr[i]:
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            cerrar = False
            if z_ok:
                if posicion == 1 and zi >= -umbral_salida:
                    cerrar = True
                elif posicion == -1 and zi <= umbral_salida:
                    cerrar = True
            if not cerrar and barras_en_posicion >= hold_max:
                cerrar = True

            if cerrar:
                if posicion == 1:
                    salida_largo_arr[i] = True
                else:
                    salida_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    salidas_largo = pd.Series(salida_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salida_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto