import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 120, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "mult_disloc": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, mult_disloc, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    eps = 1e-12
    disloc_ratio = np.maximum(abs_ret_a, abs_ret_b) / (np.minimum(abs_ret_a, abs_ret_b) + eps)
    asymmetric = disloc_ratio > mult_disloc

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["disloc_ratio"] = disloc_ratio
    out["asymmetric"] = asymmetric
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, mult_disloc, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, mult_disloc, hold_max)

    z = ind["zscore"].to_numpy()
    asym = ind["asymmetric"].fillna(False).to_numpy()

    n = len(df_a.index)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        valid = not np.isnan(zi)
        ai = bool(asym[i])

        if position == 0:
            if valid and ai and zi < -z_entry:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and ai and zi > z_entry:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (valid and abs(zi) < z_exit) or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (valid and abs(zi) < z_exit) or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto