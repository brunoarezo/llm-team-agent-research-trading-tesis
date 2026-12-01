import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "max_hold": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean().shift(1)
    desviacion = spread.rolling(ventana, min_periods=ventana).std().shift(1)
    zscore = (spread - media) / desviacion

    std_mediana = desviacion.rolling(500, min_periods=50).median()

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "std_mediana": std_mediana,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold)
    z = ind["zscore"]
    desviacion = ind["desviacion"]
    std_mediana = ind["std_mediana"]

    n = len(z)
    idx = ind.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy(copy=True)
    d_vals = desviacion.to_numpy(copy=True)
    dm_vals = std_mediana.to_numpy(copy=True)

    position = 0
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        di = d_vals[i]
        dmi = dm_vals[i]

        if np.isnan(zi) or np.isnan(di) or np.isnan(dmi):
            if position != 0:
                bars_held += 1
            continue

        regimen_valido = di > dmi

        if position == 0:
            if regimen_valido and zi <= -entry_z:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif regimen_valido and zi >= entry_z:
                entradas_corto[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if zi >= -exit_z or bars_held >= max_hold:
                salidas_largo[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if zi <= exit_z or bars_held >= max_hold:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto