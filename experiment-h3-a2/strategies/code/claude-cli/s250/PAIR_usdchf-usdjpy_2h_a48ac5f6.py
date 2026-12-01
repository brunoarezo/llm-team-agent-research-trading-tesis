import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "atr_n": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, atr_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ratio = log_a - log_b

    media = ratio.rolling(ventana, min_periods=ventana).mean()
    desv = ratio.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (ratio - media) / desv.replace(0, np.nan)

    # ATR relativo del ratio: proxy sin usar high/low (el ratio no los tiene),
    # se construye a partir del rango absoluto de variacion barra a barra del ratio.
    ratio_diff = ratio.diff().abs()
    atr_ratio = ratio_diff.rolling(atr_n, min_periods=atr_n).mean()
    atr_mediana = atr_ratio.rolling(200, min_periods=200).median()

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["atr_ratio"] = atr_ratio
    out["atr_mediana"] = atr_mediana
    out["atr_alto"] = atr_ratio > atr_mediana
    return out


def generate_signals(df_a, df_b, ventana, atr_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, atr_n, z_in, z_out, hold_max)
    z = ind["z"]
    atr_alto = ind["atr_alto"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & atr_alto.notna()

    z_vals = z.values
    atr_vals = atr_alto.values
    valido_vals = valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            # sin datos suficientes: no se opera, se mantiene lo que hubiera
            if posicion != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]
        atr_hi = atr_vals[i]

        if posicion == 0:
            if zi < -z_in and atr_hi:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_in and atr_hi:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto