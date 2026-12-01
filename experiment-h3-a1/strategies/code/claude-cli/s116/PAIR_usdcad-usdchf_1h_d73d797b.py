import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (12, 200, "int"),
    "min_std_frac": (0.3, 1.0, "float"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, min_std_frac):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean = spread.rolling(z_window).mean()
    std = spread.rolling(z_window).std()

    # todo con datos cerrados hasta la barra anterior
    mean_prev = mean.shift(1)
    std_prev = std.shift(1)
    spread_prev = spread.shift(1)

    z = (spread_prev - mean_prev) / std_prev

    long_window = int(4 * z_window)
    std_avg_recent = std_prev.rolling(long_window).mean()
    std_ok = std_prev > (min_std_frac * std_avg_recent)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["std_avg_recent"] = std_avg_recent
    out["std_ok"] = std_ok

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max, min_std_frac):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, min_std_frac)

    z = ind["z"]
    std_ok = ind["std_ok"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    std_ok_vals = std_ok.values

    for i in range(n):
        zi = z_vals[i]
        oki = std_ok_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if oki and zi < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif oki and zi > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto