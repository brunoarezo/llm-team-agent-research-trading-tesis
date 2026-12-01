import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_rel": (3, 24, "int"),
    "zwin": (200, 800, "int"),
    "z_entrada": (1.5, 3.0, "float"),
    "z_salida": (0.1, 0.7, "float"),
    "hold_max": (6, 48, "int"),
}


def _common_index(df_a, df_b):
    return df_a.index.intersection(df_b.index)


def indicators(df_a, df_b, w_rel, zwin, z_entrada, z_salida, hold_max):
    idx = _common_index(df_a, df_b)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ret_a = close_a / close_a.shift(w_rel) - 1.0
    ret_b = close_b / close_b.shift(w_rel) - 1.0
    d = ret_a - ret_b

    sigma_d = d.rolling(zwin).std().shift(1)
    z = d / sigma_d

    sigma_median = sigma_d.rolling(500).median()
    regime_ok = sigma_d > sigma_median

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["sigma_d"] = sigma_d
    out["z"] = z
    out["sigma_median"] = sigma_median
    out["regime_ok"] = regime_ok
    return out


def generate_signals(df_a, df_b, w_rel, zwin, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, w_rel, zwin, z_entrada, z_salida, hold_max)
    idx = ind.index
    z = ind["z"]
    regime_ok = ind["regime_ok"].fillna(False)

    z_stop = max(4.0, z_entrada * 2.0)
    if z_stop <= z_entrada:
        z_stop = z_entrada + 1.0

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.values
    regime_vals = regime_ok.values

    state = 0  # 0: sin posicion, 1: largo spread, -1: corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        reg = regime_vals[i]
        valid = not (isinstance(zi, float) and math.isnan(zi))

        if state == 0:
            if valid and reg:
                if zi < -z_entrada:
                    entradas_largo[i] = True
                    state = 1
                    bars_in_pos = 0
                elif zi > z_entrada:
                    entradas_corto[i] = True
                    state = -1
                    bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            do_exit = False
            if valid:
                if abs(zi) < z_salida:
                    do_exit = True
                elif abs(zi) > z_stop:
                    do_exit = True
            if bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                salidas_largo[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            do_exit = False
            if valid:
                if abs(zi) < z_salida:
                    do_exit = True
                elif abs(zi) > z_stop:
                    do_exit = True
            if bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto