import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ancla": (20, 200, "int"),
    "n_vol": (10, 100, "int"),
    "k_entrada": (1.0, 4.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, n_ancla, n_vol, k_entrada, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    ancla = r.ewm(span=n_ancla, min_periods=n_ancla).mean()
    d = r - ancla

    dr = r.diff()
    s = dr.rolling(window=n_vol, min_periods=n_vol).std()

    z = d / s

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["ancla"] = ancla
    out["d"] = d
    out["s"] = s
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ancla, n_vol, k_entrada, hold_max):
    ind = indicators(df_a, df_b, n_ancla, n_vol, k_entrada, hold_max)
    d = ind["d"]
    s = ind["s"]

    valid = d.notna() & s.notna() & (s > 0)

    barato = valid & (d < -k_entrada * s)
    caro = valid & (d > k_entrada * s)

    n = len(d)
    entradas_largo = pd.Series(False, index=d.index)
    salidas_largo = pd.Series(False, index=d.index)
    entradas_corto = pd.Series(False, index=d.index)
    salidas_corto = pd.Series(False, index=d.index)

    posicion = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    d_vals = d.values
    barato_vals = barato.values
    caro_vals = caro.values
    valid_vals = valid.values

    for i in range(n):
        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            cruce_cero = valid_vals[i] and d_vals[i] >= 0
            if cruce_cero or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruce_cero = valid_vals[i] and d_vals[i] <= 0
            if cruce_cero or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto