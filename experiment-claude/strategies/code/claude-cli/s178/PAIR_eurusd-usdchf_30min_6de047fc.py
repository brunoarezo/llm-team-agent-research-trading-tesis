import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "disp_mult": (0.5, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, disp_mult):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a + log_b  # ~ log(eurchf), sin lookahead

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    sigma_safe = sigma.replace(0.0, np.nan)
    z = (s - media) / sigma_safe

    disp_window = 4 * ventana
    disp_median = sigma.rolling(window=disp_window, min_periods=disp_window).median()

    out = pd.DataFrame(
        {
            "s": s,
            "media": media,
            "sigma": sigma,
            "z": z,
            "disp_median": disp_median,
        },
        index=s.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, disp_mult):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, disp_mult)

    z = ind["z"]
    sigma = ind["sigma"]
    disp_median = ind["disp_median"]

    disp_ok = (sigma > disp_median * disp_mult).fillna(False)
    z_valid = z.notna()

    idx = z.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    valid_vals = z_valid.to_numpy()
    ok_vals = disp_ok.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        okf = ok_vals[i]

        if position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if zi < -entry_z and okf:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z and okf:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto