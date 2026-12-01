import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (20, 200, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.1, 1.0, "float"),
    "k_stop": (3.0, 6.0, "float"),
    "shock_max": (1.5, 5.0, "float"),
}

_N_SHOCK = 3
_HOLD_MAX = 72


def indicators(df_a, df_b, n_ma, k_entrada, k_salida, k_stop, shock_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media = r.rolling(n_ma, min_periods=n_ma).mean()
    sigma = r.rolling(n_ma, min_periods=n_ma).std()

    z = (r - media) / sigma

    ret_a = log_a.diff()
    sigma_ret_a = ret_a.rolling(n_ma, min_periods=n_ma).std()
    shock_ret = log_a - log_a.shift(_N_SHOCK)
    shock_z = shock_ret.abs() / sigma_ret_a

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["shock_z"] = shock_z
    return out


def generate_signals(df_a, df_b, n_ma, k_entrada, k_salida, k_stop, shock_max):
    ind = indicators(df_a, df_b, n_ma, k_entrada, k_salida, k_stop, shock_max)
    z = ind["z"]
    shock_z = ind["shock_z"]

    valid = z.notna() & shock_z.notna()
    no_shock = shock_z <= shock_max

    entradas_largo = valid & no_shock & (z < -k_entrada)
    entradas_corto = valid & no_shock & (z > k_entrada)

    # exclusividad garantizada por construcción (z no puede ser < -k_entrada y > k_entrada a la vez)

    salidas_largo = valid & ((z >= -k_salida) | (z <= -k_stop))
    salidas_corto = valid & ((z <= k_salida) | (z >= k_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto