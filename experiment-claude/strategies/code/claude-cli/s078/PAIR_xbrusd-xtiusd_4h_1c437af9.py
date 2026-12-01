import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (3, 12, "int"),
    "umbral_div": (0.5, 4.0, "float"),
    "max_hold": (4, 30, "int"),
}


def indicators(df_a, df_b, ventana, umbral_div, max_hold):
    # Retorno acumulado (en %) de las ultimas `ventana` barras cerradas de cada pata.
    ret_a = df_a["close"].pct_change(periods=ventana) * 100.0
    ret_b = df_b["close"].pct_change(periods=ventana) * 100.0

    # Divergencia de retornos: cuanto mas se movio xbrusd que xtiusd en el mismo tramo.
    diff = ret_a - ret_b

    out = pd.DataFrame(index=diff.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["umbral_sup"] = umbral_div
    out["umbral_inf"] = -umbral_div
    return out


def generate_signals(df_a, df_b, ventana, umbral_div, max_hold):
    ind = indicators(df_a, df_b, ventana, umbral_div, max_hold)
    diff = ind["diff"]
    n = len(diff)
    diff_vals = diff.values

    entradas_largo = pd.Series(False, index=diff.index)
    salidas_largo = pd.Series(False, index=diff.index)
    entradas_corto = pd.Series(False, index=diff.index)
    salidas_corto = pd.Series(False, index=diff.index)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    entry_i = None

    for i in range(n):
        val = diff_vals[i]
        if np.isnan(val):
            continue

        if position == 0:
            if val < -umbral_div:
                entradas_largo.iloc[i] = True
                position = 1
                entry_i = i
            elif val > umbral_div:
                entradas_corto.iloc[i] = True
                position = -1
                entry_i = i

        elif position == 1:
            bars_held = i - entry_i
            if val >= 0.0 or bars_held >= max_hold:
                salidas_largo.iloc[i] = True
                position = 0
                entry_i = None

        elif position == -1:
            bars_held = i - entry_i
            if val <= 0.0 or bars_held >= max_hold:
                salidas_corto.iloc[i] = True
                position = 0
                entry_i = None

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto