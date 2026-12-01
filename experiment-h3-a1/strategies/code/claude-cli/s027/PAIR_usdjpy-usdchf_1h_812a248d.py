import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_mom": (5, 60, "int"),
    "n_vol": (10, 100, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "k_salida": (0.1, 1.5, "float"),
    "hold_bars": (5, 100, "int"),
}


def indicators(df_a, df_b, n_mom, n_vol, k_entrada, k_salida, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    mom_a = np.log(close_a / close_a.shift(n_mom))
    mom_b = np.log(close_b / close_b.shift(n_mom))

    vol_a = log_ret_a.rolling(n_vol).std()
    vol_b = log_ret_b.rolling(n_vol).std()

    escala = np.sqrt(n_mom)
    ret_norm_a = mom_a / (vol_a * escala)
    ret_norm_b = mom_b / (vol_b * escala)

    d = ret_norm_a - ret_norm_b

    out = pd.DataFrame(index=df_a.index)
    out["mom_a"] = mom_a
    out["mom_b"] = mom_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["ret_norm_a"] = ret_norm_a
    out["ret_norm_b"] = ret_norm_b
    out["d"] = d
    return out


def generate_signals(df_a, df_b, n_mom, n_vol, k_entrada, k_salida, hold_bars):
    ind = indicators(df_a, df_b, n_mom, n_vol, k_entrada, k_salida, hold_bars)
    d = ind["d"]
    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    d_vals = d.to_numpy()

    state = 0
    bars_in_position = 0

    for i in range(n):
        di = d_vals[i]
        if np.isnan(di):
            continue

        if state == 0:
            if di < -k_entrada:
                entradas_largo[i] = True
                state = 1
                bars_in_position = 0
            elif di > k_entrada:
                entradas_corto[i] = True
                state = -1
                bars_in_position = 0

        elif state == 1:
            bars_in_position += 1
            if abs(di) < k_salida or bars_in_position >= hold_bars:
                salidas_largo[i] = True
                state = 0
                bars_in_position = 0

        elif state == -1:
            bars_in_position += 1
            if abs(di) < k_salida or bars_in_position >= hold_bars:
                salidas_corto[i] = True
                state = 0
                bars_in_position = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto