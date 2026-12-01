import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (20, 200, "int"),
}


def _residuo(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    media_a = log_a.rolling(window=ventana, min_periods=ventana).mean()
    std_a = log_a.rolling(window=ventana, min_periods=ventana).std()
    media_b = log_b.rolling(window=ventana, min_periods=ventana).mean()
    std_b = log_b.rolling(window=ventana, min_periods=ventana).std()

    norm_a = (log_a - media_a) / std_a
    norm_b = (log_b - media_b) / std_b

    # Sintético eur/chf: largo eurusd + corto usdchf -> se suman las
    # series normalizadas (usdchf invertido económicamente respecto a chf,
    # por eso se resta la normalizada de usdchf para representar "vender usdchf")
    residuo = norm_a - norm_b
    return residuo


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    residuo = _residuo(df_a, df_b, ventana)

    media_res = residuo.rolling(window=ventana, min_periods=ventana).mean()
    std_res = residuo.rolling(window=ventana, min_periods=ventana).std()

    z = (residuo - media_res) / std_res

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media_residuo"] = media_res
    out["std_residuo"] = std_res
    out["z_score"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max)
    z = ind["z_score"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= barras_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= barras_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto