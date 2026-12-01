import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "min_vol": (0.3, 1.2, "float"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max, min_vol):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(window=n_z, min_periods=n_z).mean()
    std = spread.rolling(window=n_z, min_periods=n_z).std()
    med_std = std.rolling(window=n_z, min_periods=n_z).median()

    z = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["med_std"] = med_std
    out["z"] = z
    out["vol_ok"] = std >= (min_vol * med_std)

    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, hold_max, min_vol):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max, min_vol)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = z.notna()

    long_entry_raw = valid & vol_ok & (z < -z_entrada)
    short_entry_raw = valid & vol_ok & (z > z_entrada)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    long_entry_vals = long_entry_raw.values
    short_entry_vals = short_entry_raw.values
    valid_vals = valid.values

    z_stop = z_entrada + (3.0 - z_entrada) if False else None  # placeholder, overwritten below

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    # z_stop derived from z_entrada to keep it structurally above entry threshold
    z_stop_level = z_entrada + 1.0

    for i in range(n):
        if not valid_vals[i]:
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        zi = z_vals[i]

        if position == 0:
            if long_entry_vals[i] and not short_entry_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i] and not long_entry_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (abs(zi) < z_salida) or (bars_in_pos >= hold_max) or (abs(zi) > z_stop_level):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (abs(zi) < z_salida) or (bars_in_pos >= hold_max) or (abs(zi) > z_stop_level):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto