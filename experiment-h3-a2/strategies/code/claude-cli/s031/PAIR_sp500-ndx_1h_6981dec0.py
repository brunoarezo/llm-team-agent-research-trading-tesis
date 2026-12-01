import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}

def indicators(df_a, df_b, ventana, umbral_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / std

    std_mediana = std.rolling(window=500, min_periods=ventana).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["zscore"] = zscore
    out["std_mediana"] = std_mediana

    return out


def generate_signals(df_a, df_b, ventana, umbral_z):
    ind = indicators(df_a, df_b, ventana, umbral_z)
    zscore = ind["zscore"]
    std = ind["std"]
    std_mediana = ind["std_mediana"]

    zstop = umbral_z + 1.5
    max_barras = 48

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    volatilidad_suficiente = std > std_mediana

    z_vals = zscore.values
    vol_ok = volatilidad_suficiente.values
    valid = ~np.isnan(z_vals) & ~np.isnan(std_mediana.values)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    e_largo = np.zeros(n, dtype=bool)
    s_largo = np.zeros(n, dtype=bool)
    e_corto = np.zeros(n, dtype=bool)
    s_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        z = z_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            if z >= 0.0 or abs(z) > zstop or barras_en_posicion >= max_barras:
                s_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if z <= 0.0 or abs(z) > zstop or barras_en_posicion >= max_barras:
                s_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if vol_ok[i] and z < -umbral_z:
                e_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vol_ok[i] and z > umbral_z:
                e_corto[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(e_largo, index=df_a.index)
    salidas_largo = pd.Series(s_largo, index=df_a.index)
    entradas_corto = pd.Series(e_corto, index=df_a.index)
    salidas_corto = pd.Series(s_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto