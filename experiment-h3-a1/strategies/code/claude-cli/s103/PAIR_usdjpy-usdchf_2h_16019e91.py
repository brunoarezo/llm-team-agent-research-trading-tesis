import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(ventana).mean()
    std_a = log_a.rolling(ventana).std()
    z_a = (log_a - mean_a) / std_a

    mean_b = log_b.rolling(ventana).mean()
    std_b = log_b.rolling(ventana).std()
    z_b = (log_b - mean_b) / std_b

    spread = z_a - z_b

    mean_spread = spread.rolling(ventana).mean()
    std_spread = spread.rolling(ventana).std()
    z_spread = (spread - mean_spread) / std_spread

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["mean_spread"] = mean_spread
    out["std_spread"] = std_spread
    out["z_spread"] = z_spread
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z_spread"]

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna()

    in_long = False
    in_short = False
    bars_in_pos = 0

    z_vals = z.values
    idx_list = idx

    for i in range(len(idx_list)):
        zi = z_vals[i]
        if not valid.iloc[i]:
            continue

        if in_long:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                in_long = False
                bars_in_pos = 0
            continue

        if in_short:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                in_short = False
                bars_in_pos = 0
            continue

        if zi < -entry_z:
            entradas_largo.iloc[i] = True
            in_long = True
            bars_in_pos = 0
        elif zi > entry_z:
            entradas_corto.iloc[i] = True
            in_short = True
            bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto