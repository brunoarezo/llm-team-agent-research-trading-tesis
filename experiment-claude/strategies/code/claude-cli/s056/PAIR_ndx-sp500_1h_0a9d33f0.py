import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 500, "int"),
    "percentil_entrada": (5.0, 25.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, percentil_entrada, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b

    media_larga = r.rolling(window=ventana, min_periods=ventana).mean()
    d = r - media_larga

    p_bajo = d.rolling(window=ventana, min_periods=ventana).quantile(percentil_entrada / 100.0)
    p_alto = d.rolling(window=ventana, min_periods=ventana).quantile(1.0 - percentil_entrada / 100.0)
    mediana = d.rolling(window=ventana, min_periods=ventana).median()

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media_larga"] = media_larga
    out["d"] = d
    out["p_bajo"] = p_bajo
    out["p_alto"] = p_alto
    out["mediana"] = mediana

    return out


def generate_signals(df_a, df_b, ventana, percentil_entrada, hold_max):
    ind = indicators(df_a, df_b, ventana, percentil_entrada, hold_max)

    d = ind["d"]
    p_bajo = ind["p_bajo"]
    p_alto = ind["p_alto"]
    mediana = ind["mediana"]

    valid = d.notna() & p_bajo.notna() & p_alto.notna() & mediana.notna()

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_vals = d.values
    mediana_vals = mediana.values
    p_bajo_vals = p_bajo.values
    p_alto_vals = p_alto.values
    valid_vals = valid.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        di = d_vals[i]
        med = mediana_vals[i]
        pb = p_bajo_vals[i]
        pa = p_alto_vals[i]

        if position == 0:
            if di < pb:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif di > pa:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if di >= med or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if di <= med or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto