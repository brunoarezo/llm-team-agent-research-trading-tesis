import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a / close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv.replace(0, np.nan)
    ratio_prev = ratio.shift(1)
    ratio_delta = ratio - ratio_prev

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ratio_delta"] = ratio_delta

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    ratio_delta = ind["ratio_delta"]

    valid = z.notna() & ratio_delta.notna()

    barato = valid & (z < -umbral_entrada) & (ratio_delta > 0)
    caro = valid & (z > umbral_entrada) & (ratio_delta < 0)

    normalizado = valid & (z.abs() < umbral_salida)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    idx = z.index
    for i in range(n):
        if posicion == 0:
            if barato.iloc[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif caro.iloc[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if normalizado.iloc[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if normalizado.iloc[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto