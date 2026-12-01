import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "k_in": (1.0, 3.0, "float"),
    "k_out": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore(df_a, df_b, n_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b

    media = spread.rolling(window=n_z, min_periods=n_z).mean()
    desv = spread.rolling(window=n_z, min_periods=n_z).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, n_z, k_in, k_out, hold_max):
    spread, media, desv, z = _zscore(df_a, df_b, n_z)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = np.log(df_a["close"])
    out["log_b"] = np.log(df_b["close"])
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["k_in"] = k_in
    out["k_out"] = k_out

    return out


def generate_signals(df_a, df_b, n_z, k_in, k_out, hold_max):
    _, _, _, z = _zscore(df_a, df_b, n_z)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -k_in:
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > k_in:
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if abs(zi) < k_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if abs(zi) < k_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto