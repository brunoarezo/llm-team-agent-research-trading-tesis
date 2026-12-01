import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "min_move": (0.0005, 0.01, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, min_move, hold_max):
    # df_a = eurjpy, df_b = gbpjpy
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a - log_b  # log del cruce implícito eurgbp
    c = s.rolling(window=ventana, min_periods=ventana).mean()
    dev = s - c
    sigma = dev.rolling(window=ventana, min_periods=ventana).std()
    z = dev / sigma

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["c"] = c
    out["dev"] = dev
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, min_move, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, min_move, hold_max)
    z = ind["z"]
    dev = ind["dev"]

    n = len(ind)
    idx = ind.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = spread largo, -1 = spread corto
    bars_in_pos = 0

    z_vals = z.values
    dev_vals = dev.values

    for t in range(n):
        zt = z_vals[t]
        devt = dev_vals[t]

        if np.isnan(zt) or np.isnan(devt):
            continue

        if position == 1:
            bars_in_pos += 1
            if zt >= 0.0 or bars_in_pos >= hold_max:
                exits_long.iloc[t] = True
                position = 0
                bars_in_pos = 0
            continue

        if position == -1:
            bars_in_pos += 1
            if zt <= 0.0 or bars_in_pos >= hold_max:
                exits_short.iloc[t] = True
                position = 0
                bars_in_pos = 0
            continue

        # plano: evaluar entradas, exigiendo dislocación superior al coste de cruzarla
        if abs(devt) <= min_move:
            continue

        if zt < -entry_z:
            entries_long.iloc[t] = True
            position = 1
            bars_in_pos = 0
        elif zt > entry_z:
            entries_short.iloc[t] = True
            position = -1
            bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short