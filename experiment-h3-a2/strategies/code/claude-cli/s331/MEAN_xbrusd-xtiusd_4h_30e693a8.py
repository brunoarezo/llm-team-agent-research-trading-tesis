import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = close_a - close_b
    mu = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - mu) / sigma

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["mu"] = mu
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    z_prev_vals = z_prev.values

    for i in range(n):
        zc = z_vals[i]
        zp = z_prev_vals[i]

        if np.isnan(zc) or np.isnan(zp):
            continue

        if position == 0:
            # cruce hacia abajo del umbral negativo -> spread barato -> largo
            if zc <= -z_entry and zp > -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            # cruce hacia arriba del umbral positivo -> spread caro -> corto
            elif zc >= z_entry and zp < z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zc) <= z_exit or abs(zc) >= z_stop or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zc) <= z_exit or abs(zc) >= z_stop or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto