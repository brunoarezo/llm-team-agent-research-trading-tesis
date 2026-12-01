import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & z_prev.notna()

    # Primer cruce hacia abajo de -entry_z -> spread barato -> largo
    cond_entry_long = valid & (z < -entry_z) & (z_prev >= -entry_z)
    # Primer cruce hacia arriba de entry_z -> spread caro -> corto
    cond_entry_short = valid & (z > entry_z) & (z_prev <= entry_z)

    entradas_largo = cond_entry_long
    entradas_corto = cond_entry_short & (~cond_entry_long)

    # Simulación secuencial para gestionar salidas por reversión o por tiempo máximo,
    # sin usar información futura (solo estado hasta la barra actual).
    position = 0  # 0 sin posición, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    exit_long_list = [False] * n
    exit_short_list = [False] * n
    entry_long_list = [False] * n
    entry_short_list = [False] * n

    z_vals = z.values
    z_valid = valid.values
    entry_long_vals = entradas_largo.values
    entry_short_vals = entradas_corto.values

    for i in range(n):
        if not z_valid[i]:
            continue

        zi = z_vals[i]

        if position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                exit_long_list[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                exit_short_list[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if entry_long_vals[i]:
                entry_long_list[i] = True
                position = 1
                bars_in_pos = 0
            elif entry_short_vals[i]:
                entry_short_list[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entry_long_list, index=idx)
    entradas_corto = pd.Series(entry_short_list, index=idx)
    salidas_largo = pd.Series(exit_long_list, index=idx)
    salidas_corto = pd.Series(exit_short_list, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto