import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=1)
    zscore = (spread - media) / desviacion
    zscore_prev = zscore.shift(1)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "zscore_prev": zscore_prev,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["zscore"].values
    z_prev = ind["zscore_prev"].values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    raw_long = np.zeros(n, dtype=bool)
    raw_short = np.zeros(n, dtype=bool)
    for i in range(n):
        if math.isnan(z[i]) or math.isnan(z_prev[i]):
            continue
        if z[i] < -entry_z and z_prev[i] <= z[i]:
            raw_long[i] = True
        elif z[i] > entry_z and z_prev[i] >= z[i]:
            raw_short[i] = True

    position = 0
    bars_in_trade = 0
    for i in range(n):
        if position == 0:
            if raw_long[i]:
                entradas_largo[i] = True
                position = 1
                bars_in_trade = 0
            elif raw_short[i]:
                entradas_corto[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            zi = z[i]
            exit_cond = bars_in_trade >= hold_max
            if not math.isnan(zi) and abs(zi) < exit_z:
                exit_cond = True
            if position == 1 and exit_cond:
                salidas_largo[i] = True
                position = 0
                bars_in_trade = 0
            elif position == -1 and exit_cond:
                salidas_corto[i] = True
                position = 0
                bars_in_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto