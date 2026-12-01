import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _prep(df_a, df_b, z_n):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(a)
    log_b = np.log(b)

    mean_a = log_a.rolling(z_n).mean()
    std_a = log_a.rolling(z_n).std()
    mean_b = log_b.rolling(z_n).mean()
    std_b = log_b.rolling(z_n).std()

    z_a = (log_a - mean_a) / std_a
    z_b = (log_b - mean_b) / std_b

    spread = z_a - z_b

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_a = ret_a.rolling(z_n).std()
    vol_b = ret_b.rolling(z_n).std()
    vol_joint = vol_a + vol_b
    # media de largo plazo causal (solo usa barras pasadas y la actual)
    vol_long = vol_joint.expanding(min_periods=z_n).mean()
    vol_ratio = vol_joint / vol_long

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["vol_joint"] = vol_joint
    out["vol_long"] = vol_long
    out["vol_ratio"] = vol_ratio
    return out


def indicators(df_a, df_b, z_n, z_entrada, z_salida, mult_vol, hold_max):
    return _prep(df_a, df_b, z_n)


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, mult_vol, hold_max):
    data = _prep(df_a, df_b, z_n)
    idx = data.index
    n = len(idx)

    spread = data["spread"].to_numpy()
    vol_ratio = data["vol_ratio"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_since_entry = 0

    for i in range(n):
        s = spread[i]
        vr = vol_ratio[i]
        if math.isnan(s) or math.isnan(vr):
            continue

        if position == 0:
            if s < -z_entrada and vr <= mult_vol:
                position = 1
                bars_since_entry = 0
                entradas_largo[i] = True
            elif s > z_entrada and vr <= mult_vol:
                position = -1
                bars_since_entry = 0
                entradas_corto[i] = True

        elif position == 1:
            bars_since_entry += 1
            if s >= -z_salida or bars_since_entry >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_since_entry = 0

        elif position == -1:
            bars_since_entry += 1
            if s <= z_salida or bars_since_entry >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_since_entry = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )