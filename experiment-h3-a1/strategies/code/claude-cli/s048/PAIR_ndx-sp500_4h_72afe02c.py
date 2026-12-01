import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (2, 20, "int"),
    "vol_n": (20, 120, "int"),
    "z_entrada": (1.5, 4.0, "float"),
    "z_salida": (0.2, 1.5, "float"),
    "hold_max": (10, 80, "int"),
}


def _dislocacion(df_a, df_b, k):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ret_a = log_a - log_a.shift(k)
    ret_b = log_b - log_b.shift(k)
    d = ret_a - ret_b
    return d


def indicators(df_a, df_b, k, vol_n, z_entrada, z_salida, hold_max):
    d = _dislocacion(df_a, df_b, k)
    sigma = d.rolling(vol_n, min_periods=vol_n).std(ddof=0)
    d_est = d / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a_k"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(k)
    out["ret_b_k"] = np.log(df_b["close"]) - np.log(df_b["close"]).shift(k)
    out["d"] = d
    out["sigma_d"] = sigma
    out["d_est"] = d_est
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    return out


def generate_signals(df_a, df_b, k, vol_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, k, vol_n, z_entrada, z_salida, hold_max)
    d_est = ind["d_est"]
    idx = d_est.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_vals = d_est.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        val = d_vals[i]
        if np.isnan(val):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if val <= -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif val >= z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if val >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if val <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto