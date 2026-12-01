import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (150, 600, "int"),
    "entry_z": (1.5, 3.5, "float"),
    "exit_z": (0.2, 1.5, "float"),
    "slope_n": (3, 30, "int"),
    "max_hold": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana_larga, entry_z, exit_z, slope_n, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    mean_r = r.rolling(ventana_larga, min_periods=ventana_larga).mean()
    std_r = r.rolling(ventana_larga, min_periods=ventana_larga).std()
    std_r_safe = std_r.replace(0.0, np.nan)
    z = (r - mean_r) / std_r_safe
    slope = r - r.shift(slope_n)

    out = pd.DataFrame(
        {
            "r": r,
            "mean_r": mean_r,
            "std_r": std_r,
            "z": z,
            "slope": slope,
        },
        index=r.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_larga, entry_z, exit_z, slope_n, max_hold):
    ind = indicators(df_a, df_b, ventana_larga, entry_z, exit_z, slope_n, max_hold)
    z = ind["z"]
    slope = ind["slope"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    raw_long = (z < -entry_z) & (slope > 0)
    raw_short = (z > entry_z) & (slope < 0)

    z_vals = z.values
    raw_long_vals = raw_long.values
    raw_short_vals = raw_short.values

    position = 0
    entry_bar = -1

    for i in range(n):
        if np.isnan(z_vals[i]):
            continue

        if position == 1:
            bars_held = i - entry_bar
            if abs(z_vals[i]) < exit_z or bars_held >= max_hold:
                salidas_largo.iloc[i] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            bars_held = i - entry_bar
            if abs(z_vals[i]) < exit_z or bars_held >= max_hold:
                salidas_corto.iloc[i] = True
                position = 0
                entry_bar = -1

        if position == 0:
            if raw_long_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                entry_bar = i
            elif raw_short_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                entry_bar = i

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto