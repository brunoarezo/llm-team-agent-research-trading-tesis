import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ret_window": (5, 40, "int"),
    "z_window": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ret_window, z_window, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(ret_window))
    ret_b = np.log(close_b / close_b.shift(ret_window))

    d = ret_a - ret_b
    mean_d = d.rolling(z_window).mean()
    std_d = d.rolling(z_window).std()

    z = (d - mean_d) / std_d

    # Desplazamiento de una barra: todo lo usado para decidir en la barra t
    # se basa en información conocida al cierre de t-1.
    z_shifted = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    out["z_shifted"] = z_shifted

    return out


def generate_signals(df_a, df_b, ret_window, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ret_window, z_window, z_entry, z_exit, hold_max)
    z = ind["z_shifted"]

    n = len(z)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position == 1:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short