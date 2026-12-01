import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "atr_n": (5, 60, "int"),
    "n_in": (1.0, 4.0, "float"),
    "n_out": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_atr(dif, atr_n):
    diff_abs = dif.diff().abs()
    atr = diff_abs.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df_a, df_b, ma_n, atr_n, n_in, n_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    dif = close_a - close_b
    media = dif.rolling(ma_n, min_periods=ma_n).mean()
    atr = _spread_atr(dif, atr_n)

    n = (dif - media) / atr

    out = pd.DataFrame(index=dif.index)
    out["dif"] = dif
    out["media"] = media
    out["atr"] = atr
    out["n"] = n
    return out


def generate_signals(df_a, df_b, ma_n, atr_n, n_in, n_out, hold_max):
    ind = indicators(df_a, df_b, ma_n, atr_n, n_in, n_out, hold_max)
    dif = ind["dif"]
    n = ind["n"]

    dif_prev1 = dif.shift(1)
    dif_prev2 = dif.shift(2)
    n_prev = n.shift(1)

    valid = n.notna() & n_prev.notna() & dif_prev1.notna() & dif_prev2.notna()

    # Entrada largo del spread: spread muy barato y ya no ampliando el extremo
    # (dif venia bajando, ahora la barra previa cerrada subio respecto a la anterior)
    cond_narrowing_low = dif_prev1 > dif_prev2
    entradas_largo = valid & (n < -n_in) & cond_narrowing_low

    # Entrada corto del spread: spread muy caro y ya no ampliando el extremo
    cond_narrowing_high = dif_prev1 < dif_prev2
    entradas_corto = valid & (n > n_in) & cond_narrowing_high

    # Evitar solapamiento simultaneo (no deberia poder pasar por signos opuestos,
    # pero se fuerza exclusividad por seguridad)
    ambos = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~ambos
    entradas_corto = entradas_corto & ~ambos

    n_index = n.index
    n_vals = n.values
    entradas_largo_arr = entradas_largo.values.copy()
    entradas_corto_arr = entradas_corto.values.copy()

    salidas_largo_arr = np.zeros(len(n_index), dtype=bool)
    salidas_corto_arr = np.zeros(len(n_index), dtype=bool)

    in_long = False
    in_short = False
    bars_in_pos = 0

    for i in range(len(n_index)):
        nv = n_vals[i]
        nan_n = np.isnan(nv)

        if in_long:
            bars_in_pos += 1
            cond_out = (not nan_n and abs(nv) < n_out) or (bars_in_pos >= hold_max)
            if cond_out:
                salidas_largo_arr[i] = True
                in_long = False
                bars_in_pos = 0
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
                continue
            else:
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
                continue

        if in_short:
            bars_in_pos += 1
            cond_out = (not nan_n and abs(nv) < n_out) or (bars_in_pos >= hold_max)
            if cond_out:
                salidas_corto_arr[i] = True
                in_short = False
                bars_in_pos = 0
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
                continue
            else:
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
                continue

        # no hay posicion abierta
        if entradas_largo_arr[i]:
            in_long = True
            bars_in_pos = 0
            entradas_corto_arr[i] = False
        elif entradas_corto_arr[i]:
            in_short = True
            bars_in_pos = 0
            entradas_largo_arr[i] = False

    entradas_largo_final = pd.Series(entradas_largo_arr, index=n_index)
    salidas_largo_final = pd.Series(salidas_largo_arr, index=n_index)
    entradas_corto_final = pd.Series(entradas_corto_arr, index=n_index)
    salidas_corto_final = pd.Series(salidas_corto_arr, index=n_index)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final