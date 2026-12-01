import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    mean_a = log_a.rolling(window=ventana, min_periods=ventana).mean()
    std_a = log_a.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    mean_b = log_b.rolling(window=ventana, min_periods=ventana).mean()
    std_b = log_b.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z_a = (log_a - mean_a) / std_a.replace(0.0, np.nan)
    z_b = (log_b - mean_b) / std_b.replace(0.0, np.nan)

    spread = z_a + z_b

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    spread_z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["spread_z"] = spread_z

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    spread_z = ind["spread_z"]

    n = len(spread_z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = spread_z.to_numpy()

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            continue

        if position == 0:
            if z < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif z > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if z >= -z_salida or bars_in_trade >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if z <= z_salida or bars_in_trade >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto