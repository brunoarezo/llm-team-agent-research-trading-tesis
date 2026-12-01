import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 60, "int"),
    "umbral_bajo": (0.05, 0.35, "float"),
    "umbral_salida": (0.55, 0.95, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_rango, umbral_bajo, umbral_salida, hold_max):
    high_max = df["high"].rolling(window=n_rango, min_periods=n_rango).max()
    low_min = df["low"].rolling(window=n_rango, min_periods=n_rango).min()
    rango = high_max - low_min

    pos = (df["close"] - low_min) / rango.replace(0.0, np.nan)
    pos = pos.clip(lower=0.0, upper=1.0)

    close_prev = df["close"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["high_max"] = high_max
    out["low_min"] = low_min
    out["rango"] = rango
    out["pos"] = pos
    out["close_prev"] = close_prev
    return out


def generate_signals(df, n_rango, umbral_bajo, umbral_salida, hold_max):
    ind = indicators(df, n_rango, umbral_bajo, umbral_salida, hold_max)
    pos = ind["pos"]

    retroceso_vivo = df["close"] < ind["close_prev"]

    raw_entry = (pos < umbral_bajo) & retroceso_vivo & pos.notna()
    raw_exit_signal = (pos > umbral_salida) & pos.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = raw_entry.to_numpy()
    exit_signal_vals = raw_exit_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_signal_vals[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits