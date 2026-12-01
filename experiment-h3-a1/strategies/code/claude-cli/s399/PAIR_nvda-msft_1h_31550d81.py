import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 0.75, "float"),
    "hold_max": (5, 50, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    log_ratio = np.log(a) - np.log(b)
    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    sigma = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)
    sigma_segura = sigma.where(sigma > 0)
    zscore = (log_ratio - media) / sigma_segura

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "sigma": sigma,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_z:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo.iloc[i] = True
            elif zi > umbral_z:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto.iloc[i] = True

        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto