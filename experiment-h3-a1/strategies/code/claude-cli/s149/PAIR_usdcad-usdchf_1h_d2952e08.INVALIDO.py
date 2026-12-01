import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_disp": (0.0005, 0.02, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, min_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, min_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, min_disp, hold_max)
    z = ind["z"]
    disp = ind["desviacion"]

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    disp_vals = disp.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if math.isnan(zi) or math.isnan(di):
            continue

        if position == 0:
            if zi < -entry_z and di > min_disp:
                entries_long.iloc[i] = True
                position = 1
                entry_bar = i
            elif zi > entry_z and di > min_disp:
                entries_short.iloc[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_open = i - entry_bar
            if abs(zi) < exit_z or bars_open >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            bars_open = i - entry_bar
            if abs(zi) < exit_z or bars_open >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                entry_bar = -1

    return entries_long, exits_long, entries_short, exits_short