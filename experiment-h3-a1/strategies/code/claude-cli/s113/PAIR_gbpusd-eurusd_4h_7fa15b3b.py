import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desviacion

    return pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
        },
        index=idx,
    )


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    position = 0
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]
        if np.isnan(zv):
            continue

        if position == 0:
            if zv < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (abs(zv) < exit_z) or (bars_in_pos >= hold_max):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (abs(zv) < exit_z) or (bars_in_pos >= hold_max):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto