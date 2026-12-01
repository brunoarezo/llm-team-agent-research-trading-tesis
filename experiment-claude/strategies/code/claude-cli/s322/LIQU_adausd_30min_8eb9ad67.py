import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (40, 150, "int"),
    "k": (1.5, 3.5, "float"),
    "m": (1.3, 3.0, "float"),
    "n_salida": (5, 30, "int"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, n, k, m, n_salida, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    std_ret = ret.rolling(window=n, min_periods=n).std()
    mean_vol = volume.rolling(window=n, min_periods=n).mean()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    sma_exit = close.rolling(window=n_salida, min_periods=n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["std_ret"] = std_ret
    out["z_thresh"] = -k * std_ret
    out["mean_vol"] = mean_vol
    out["vol_ratio"] = volume / mean_vol
    out["close_pos"] = close_pos
    out["sma_exit"] = sma_exit

    return out


def generate_signals(df, n, k, m, n_salida, hold_max):
    ind = indicators(df, n, k, m, n_salida, hold_max)
    close = df["close"]

    cond_drop = ind["ret"] <= ind["z_thresh"]
    cond_vol = ind["vol_ratio"] >= m
    cond_pos = ind["close_pos"] <= (1.0 / 3.0)

    trigger = (cond_drop & cond_vol & cond_pos).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n_bars = len(df)
    in_position = False
    entry_idx = -1

    trigger_arr = trigger.to_numpy()
    close_arr = close.to_numpy()
    sma_exit_arr = ind["sma_exit"].to_numpy()

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    i = 0
    while i < n_bars:
        if not in_position:
            if trigger_arr[i] and (i + 1) < n_bars:
                entries_arr[i + 1] = True
                in_position = True
                entry_idx = i + 1
                i += 1
                continue
        else:
            bars_held = i - entry_idx
            sma_val = sma_exit_arr[i]
            exit_signal = (not np.isnan(sma_val)) and (close_arr[i] > sma_val)
            if exit_signal or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
        i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits