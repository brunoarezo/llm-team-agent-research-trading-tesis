import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hi_len": (250, 1000, "int"),
    "theta_in": (0.005, 0.03, "float"),
    "theta_out": (0.04, 0.12, "float"),
    "max_hold": (20, 160, "int"),
}


def indicators(df, hi_len, theta_in, theta_out, max_hold):
    high = df["high"]
    close = df["close"]

    # Máximo rodante del high sobre las últimas hi_len barras, usando solo
    # información hasta la barra actual (sin shift negativo ni centrado).
    rolling_high = high.rolling(window=hi_len, min_periods=hi_len).max()

    # Distancia relativa del cierre al máximo rodante (valor continuo).
    dist_to_high = (close / rolling_high) - 1.0

    entry_threshold = 1.0 - theta_in
    exit_threshold = 1.0 - theta_out

    ratio = close / rolling_high

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["dist_to_high"] = dist_to_high
    out["ratio_close_to_high"] = ratio
    out["entry_threshold_level"] = entry_threshold
    out["exit_threshold_level"] = exit_threshold
    return out


def generate_signals(df, hi_len, theta_in, theta_out, max_hold):
    close = df["close"]
    high = df["high"]
    n = len(df)

    rolling_high = high.rolling(window=hi_len, min_periods=hi_len).max()
    ratio = close / rolling_high

    entry_level = 1.0 - theta_in
    exit_level = 1.0 - theta_out

    raw_entry_cond = ratio >= entry_level
    raw_exit_cond = ratio < exit_level

    # Usamos la condición evaluada en la barra cerrada anterior (shift(1))
    # para ejecutar en la apertura de la barra siguiente, evitando look-ahead.
    entry_signal_prev = raw_entry_cond.shift(1).fillna(False)
    exit_signal_prev = raw_exit_cond.shift(1).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = entry_signal_prev.to_numpy()
    exit_vals = exit_signal_prev.to_numpy()
    valid_vals = rolling_high.shift(1).notna().to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if valid_vals[i] and entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            should_exit = exit_vals[i] or (bars_in_position >= max_hold)
            if should_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits