import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ventana": (3, 24, "int"),
    "n_norm": (20, 200, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (3, 48, "int"),
}


def _ret_diff(df_a, df_b, n_ventana):
    ret_a = df_a["close"].pct_change(n_ventana)
    ret_b = df_b["close"].pct_change(n_ventana)
    return ret_a - ret_b


def indicators(df_a, df_b, n_ventana, n_norm, k, hold_max):
    diff = _ret_diff(df_a, df_b, n_ventana)
    std = diff.rolling(n_norm).std()
    z = diff / std

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = df_a["close"].pct_change(n_ventana)
    out["ret_b"] = df_b["close"].pct_change(n_ventana)
    out["diff"] = diff
    out["std"] = std
    out["z"] = z
    out["upper"] = k
    out["lower"] = -k
    return out


def generate_signals(df_a, df_b, n_ventana, n_norm, k, hold_max):
    ind = indicators(df_a, df_b, n_ventana, n_norm, k, hold_max)
    diff = ind["diff"]
    z = ind["z"]

    index = df_a.index
    n = len(index)

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    valid = diff.notna() & z.notna()

    cheap = valid & (z < -k)
    expensive = valid & (z > k)

    diff_prev = diff.shift(1)
    cross_zero = valid & diff_prev.notna() & (
        ((diff_prev < 0) & (diff >= 0)) | ((diff_prev > 0) & (diff <= 0))
    )

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    diff_vals = diff.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    cross_vals = cross_zero.values

    for i in range(n):
        if position == 0:
            if cheap_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = cross_vals[i] or (bars_in_pos >= hold_max)
            if exit_now:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto