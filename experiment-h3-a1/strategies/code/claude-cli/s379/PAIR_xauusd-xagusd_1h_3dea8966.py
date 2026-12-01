import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 600, "int"),
    "entry_k": (1.0, 3.5, "float"),
    "max_hold": (24, 400, "int"),
}


def indicators(df_a, df_b, ventana, entry_k, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a / close_b)

    centro = r.rolling(ventana, min_periods=ventana).median()
    abs_dev = (r - centro).abs()
    escala = abs_dev.rolling(ventana, min_periods=ventana).median()

    d = (r - centro) / escala.replace(0, np.nan)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["centro"] = centro
    out["escala"] = escala
    out["d"] = d
    return out


def generate_signals(df_a, df_b, ventana, entry_k, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_k, max_hold)
    d = ind["d"]

    n = len(d)
    entradas_largo = pd.Series(False, index=d.index)
    salidas_largo = pd.Series(False, index=d.index)
    entradas_corto = pd.Series(False, index=d.index)
    salidas_corto = pd.Series(False, index=d.index)

    d_vals = d.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        val = d_vals[i]

        if np.isnan(val):
            continue

        if estado == 0:
            if val < -entry_k:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif val > entry_k:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if val >= 0 or barras_en_pos >= max_hold:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if val <= 0 or barras_en_pos >= max_hold:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto