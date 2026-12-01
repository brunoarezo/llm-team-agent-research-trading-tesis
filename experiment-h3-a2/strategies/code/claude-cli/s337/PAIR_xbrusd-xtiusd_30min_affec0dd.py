import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_look": (20, 200, "int"),
    "d": (1.0, 3.0, "float"),
    "f": (0.1, 0.6, "float"),
    "r": (0.2, 0.8, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df_a, df_b, vol_look, d, f, r, hold_max):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    diff = ret_a - ret_b
    diff_std = diff.rolling(vol_look).std()

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["diff_std"] = diff_std
    out["threshold"] = d * diff_std
    out["abs_ret_a"] = abs_ret_a
    out["abs_ret_b"] = abs_ret_b
    return out


def generate_signals(df_a, df_b, vol_look, d, f, r, hold_max):
    ind = indicators(df_a, df_b, vol_look, d, f, r, hold_max)

    diff = ind["diff"]
    threshold = ind["threshold"]
    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]
    abs_ret_a = ind["abs_ret_a"]
    abs_ret_b = ind["abs_ret_b"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = diff.notna() & threshold.notna() & ret_a.notna() & ret_b.notna()

    # Spread barato (entrar largo): ret_a << ret_b, dislocacion grande,
    # y la pata que no se mueve (b) es pequeña respecto a la que se mueve (a).
    cond_barato = (
        valid
        & (diff < -threshold)
        & (abs_ret_b < f * abs_ret_a)
    )

    # Spread caro (entrar corto): ret_a >> ret_b, dislocacion grande,
    # y la pata que no se mueve (a) es pequeña respecto a la que se mueve (b).
    cond_caro = (
        valid
        & (diff > threshold)
        & (abs_ret_a < f * abs_ret_b)
    )

    entradas_largo = cond_barato & ~cond_caro
    entradas_corto = cond_caro & ~cond_barato

    # --- Gestion de estado para salidas ---
    position = 0  # 1 largo spread, -1 corto spread, 0 plano
    entry_idx = None
    cum_diff = 0.0
    initial_move = 0.0

    diff_vals = diff.values
    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        d_i = diff_vals[i]
        has_diff = not np.isnan(d_i)

        if position == 0:
            if entradas_largo_arr[i]:
                position = 1
                entry_idx = i
                cum_diff = 0.0
                initial_move = abs(d_i) if has_diff else 0.0
                entradas_largo_final[i] = True
            elif entradas_corto_arr[i]:
                position = -1
                entry_idx = i
                cum_diff = 0.0
                initial_move = abs(d_i) if has_diff else 0.0
                entradas_corto_final[i] = True
        else:
            if has_diff:
                cum_diff += d_i
            bars_held = i - entry_idx

            if position == 1:
                # el spread barato se revierte cuando diff acumulado sube (se recupera)
                reverted = (initial_move > 0) and (cum_diff >= r * initial_move)
                if reverted or bars_held >= hold_max:
                    salidas_largo_arr[i] = True
                    position = 0
                    entry_idx = None
                    cum_diff = 0.0
                    initial_move = 0.0
            elif position == -1:
                reverted = (initial_move > 0) and (-cum_diff >= r * initial_move)
                if reverted or bars_held >= hold_max:
                    salidas_corto_arr[i] = True
                    position = 0
                    entry_idx = None
                    cum_diff = 0.0
                    initial_move = 0.0

    entradas_largo = pd.Series(entradas_largo_final, index=idx)
    entradas_corto = pd.Series(entradas_corto_final, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto