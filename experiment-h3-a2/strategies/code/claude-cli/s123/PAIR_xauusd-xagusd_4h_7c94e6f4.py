import pandas as pd
import numpy as np

PARAM_SPACE = {
    "r_window": (5, 40, "int"),
    "std_window": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, r_window, std_window, z_entry, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(r_window)
    ret_b = log_b - log_b.shift(r_window)

    d = ret_b - ret_a

    d_std = d.rolling(window=std_window).std()
    d_norm = d / d_std

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["d_std"] = d_std
    out["d_norm"] = d_norm

    return out


def generate_signals(df_a, df_b, r_window, std_window, z_entry, hold_max):
    ind = indicators(df_a, df_b, r_window, std_window, z_entry, hold_max)
    d_norm = ind["d_norm"]

    n = len(d_norm)
    entradas_largo = pd.Series(False, index=d_norm.index)
    salidas_largo = pd.Series(False, index=d_norm.index)
    entradas_corto = pd.Series(False, index=d_norm.index)
    salidas_corto = pd.Series(False, index=d_norm.index)

    valid = d_norm.notna()
    values = d_norm.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid.iloc[i]:
            continue

        v = values[i]
        prev = values[i - 1] if i > 0 and valid.iloc[i - 1] else np.nan

        if position == 0:
            if v < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif v > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            crossed_up = (not np.isnan(prev)) and prev < 0 and v >= 0
            if crossed_up or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            crossed_down = (not np.isnan(prev)) and prev > 0 and v <= 0
            if crossed_down or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto