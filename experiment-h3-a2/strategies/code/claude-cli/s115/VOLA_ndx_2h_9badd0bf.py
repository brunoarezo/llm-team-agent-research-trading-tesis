import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (3, 15, "int"),
    "n_largo": (20, 80, "int"),
    "ratio_entrada": (0.3, 0.8, "float"),
    "ratio_salida": (0.8, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_corto, n_largo, ratio_entrada, ratio_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_corto = true_range.rolling(window=n_corto, min_periods=n_corto).mean()
    atr_largo = true_range.rolling(window=n_largo, min_periods=n_largo).mean()
    ratio = atr_corto / atr_largo
    sma_largo = close.rolling(window=n_largo, min_periods=n_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio"] = ratio
    out["sma_largo"] = sma_largo
    return out


def generate_signals(df, n_corto, n_largo, ratio_entrada, ratio_salida, hold_max):
    ind = indicators(df, n_corto, n_largo, ratio_entrada, ratio_salida, hold_max)
    ratio = ind["ratio"]
    sma_largo = ind["sma_largo"]
    close = df["close"]

    entry_cond = (ratio < ratio_entrada) & (close > sma_largo)
    exit_vol_cond = ratio > ratio_salida

    entry_cond = entry_cond.fillna(False)
    exit_vol_cond = exit_vol_cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_cond.to_numpy()
    exit_vals = exit_vol_cond.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_vals[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits