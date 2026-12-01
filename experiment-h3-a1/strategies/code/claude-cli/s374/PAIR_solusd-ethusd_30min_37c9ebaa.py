import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "min_disp": (0.001, 0.05, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, min_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    disp = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    z = (log_ratio - media) / disp.replace(0.0, np.nan)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["disp"] = disp
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, min_disp, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, min_disp, hold_max)
    z = ind["z"]
    disp = ind["disp"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    disp_vals = disp.to_numpy()

    valid = ~np.isnan(z_vals) & ~np.isnan(disp_vals)
    disp_ok = valid & (disp_vals > min_disp)

    is_long = False
    is_short = False
    bars_since_entry = 0

    for i in range(n):
        v = valid[i]
        zi = z_vals[i] if v else np.nan
        ok = disp_ok[i]

        if is_long:
            bars_since_entry += 1
            if v and ((abs(zi) < z_exit) or (bars_since_entry >= hold_max)):
                salidas_largo.iloc[i] = True
                is_long = False
                bars_since_entry = 0
        elif is_short:
            bars_since_entry += 1
            if v and ((abs(zi) < z_exit) or (bars_since_entry >= hold_max)):
                salidas_corto.iloc[i] = True
                is_short = False
                bars_since_entry = 0

        if (not is_long) and (not is_short) and ok:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                is_long = True
                bars_since_entry = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                is_short = True
                bars_since_entry = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto