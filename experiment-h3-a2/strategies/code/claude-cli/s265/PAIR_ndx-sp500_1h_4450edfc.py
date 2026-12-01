import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ancla_barras": (150, 600, "int"),
    "k": (1.0, 3.0, "float"),
    "salida_k": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ancla_barras, k, salida_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = close_a / close_b
    anchor = r.rolling(window=ancla_barras, min_periods=ancla_barras).mean()
    d = (r - anchor) / anchor
    s = d.rolling(window=ancla_barras, min_periods=ancla_barras).std()

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    z = d / s.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["anchor"] = anchor
    out["d"] = d
    out["s"] = s
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    return out


def generate_signals(df_a, df_b, ancla_barras, k, salida_k, hold_max):
    ind = indicators(df_a, df_b, ancla_barras, k, salida_k, hold_max)

    d = ind["d"].to_numpy()
    s = ind["s"].to_numpy()
    ret_a = ind["ret_a"].to_numpy()
    ret_b = ind["ret_b"].to_numpy()

    n = len(d)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 sin posicion, 1 largo spread (compra ndx/vende sp500), -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        di = d[i]
        si = s[i]
        rai = ret_a[i]
        rbi = ret_b[i]

        valid = not (math.isnan(di) or math.isnan(si) or si == 0.0)

        decompresion_barata = valid and (rai < 0.0) and (rbi >= 0.0)
        decompresion_cara = valid and (rai > 0.0) and (rbi <= 0.0)

        entrada_larga_cond = valid and decompresion_barata and (di < -k * si)
        entrada_corta_cond = valid and decompresion_cara and (di > k * si)
        vuelta_banda = valid and (abs(di) < salida_k * si)

        if position == 0:
            if entrada_larga_cond:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif entrada_corta_cond:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if vuelta_banda or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if vuelta_banda or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto