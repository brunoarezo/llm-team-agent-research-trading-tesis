import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (3, 48, "int"),
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (6, 200, "int"),
}


def _compute_core(df_a, df_b, n_ret, n_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change(n_ret)
    ret_b = close_b.pct_change(n_ret)

    d = ret_a - ret_b

    mean_d = d.rolling(n_z).mean()
    std_d = d.rolling(n_z).std()

    z = (d - mean_d) / std_d.replace(0.0, np.nan)

    return ret_a, ret_b, d, mean_d, std_d, z


def indicators(df_a, df_b, n_ret, n_z, z_in, z_out, hold_max):
    ret_a, ret_b, d, mean_d, std_d, z = _compute_core(df_a, df_b, n_ret, n_z)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = d
    out["mean_diff"] = mean_d
    out["std_diff"] = std_d
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ret, n_z, z_in, z_out, hold_max):
    _, _, _, _, _, z = _compute_core(df_a, df_b, n_ret, n_z)

    n = len(z)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()

    state = 0  # 0: sin posicion, 1: largo spread, -1: corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if state != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if state == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    state = 0
                    bars_in_pos = 0
            continue

        if state == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = abs(zi) < z_out or bars_in_pos >= hold_max
            if salir:
                if state == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto