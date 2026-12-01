import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (60, 400, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "min_move": (0.001, 0.02, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df_a, df_b, ventana_larga, entry_z, min_move, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    min_periods = max(2, ventana_larga // 2)
    c = r.rolling(window=ventana_larga, min_periods=min_periods).median()
    resid = r - c
    s = resid.rolling(window=ventana_larga, min_periods=min_periods).std()

    z = resid / s.replace(0.0, np.nan)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["c"] = c
    out["resid"] = resid
    out["s"] = s
    out["z"] = z
    out["abs_move"] = resid.abs()
    return out


def generate_signals(df_a, df_b, ventana_larga, entry_z, min_move, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, entry_z, min_move, hold_max)
    z = ind["z"]
    abs_move = ind["abs_move"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    move_vals = abs_move.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        mi = move_vals[i]

        if np.isnan(zi) or np.isnan(mi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            valid = mi > min_move
            if valid and zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= 0 or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= 0 or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto