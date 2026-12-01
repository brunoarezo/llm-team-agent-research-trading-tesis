import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ma": (100, 300, "int"),
    "n_std": (20, 120, "int"),
    "k_entrada": (1.5, 4.0, "float"),
    "k_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_ma, n_std, k_entrada, k_salida, hold_max):
    close = df["close"]
    sma = close.rolling(n_ma, min_periods=n_ma).mean()
    dev_rel = close / sma - 1.0
    dev_std = dev_rel.rolling(n_std, min_periods=n_std).std()
    d = dev_rel / dev_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["dev_rel"] = dev_rel
    out["dev_std"] = dev_std
    out["d"] = d
    return out


def generate_signals(df, n_ma, n_std, k_entrada, k_salida, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, n_std, k_entrada, k_salida, hold_max)
    d = ind["d"]
    sma = ind["sma"]

    close_up = close > close.shift(1)

    raw_entry = (d <= -k_entrada) & close_up & d.notna()
    raw_exit_signal = (close > sma) | (d >= -k_salida)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    idx = df.index
    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_exit_signal.to_numpy()

    entries_arr = np.zeros(len(idx), dtype=bool)
    exits_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_vals[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits