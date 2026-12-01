import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (15, 150, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "std_min": (0.0, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, std_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    spread_mean = log_spread.rolling(n_z).mean()
    spread_std = log_spread.rolling(n_z).std()

    z = (log_spread - spread_mean) / spread_std

    long_term_std = log_spread.rolling(200).std()
    std_ratio = spread_std / long_term_std

    out = pd.DataFrame(index=log_spread.index)
    out["log_spread"] = log_spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["long_term_std"] = long_term_std
    out["std_ratio"] = std_ratio
    out["std_ok"] = std_ratio > std_min

    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, std_min, hold_max):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, std_min, hold_max)

    z = ind["z"]
    std_ok = ind["std_ok"].fillna(False)

    n = len(z)
    index = z.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.values
    std_ok_vals = std_ok.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok = std_ok_vals[i]

        if math.isnan(zi):
            continue

        if position == 0:
            if ok and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif ok and zi > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_salida or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_salida or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto