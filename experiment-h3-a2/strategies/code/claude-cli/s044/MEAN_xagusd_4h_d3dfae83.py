import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (20, 90, "int"),
    "n_slow": (100, 300, "int"),
    "k_entry": (1.0, 3.5, "float"),
    "k_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_ma, n_slow, k_entry, k_stop, hold_max):
    close = df["close"]

    ma_fast = close.rolling(window=n_ma, min_periods=n_ma).mean()
    std_fast = close.rolling(window=n_ma, min_periods=n_ma).std()
    ma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()

    lower_entry = ma_fast - k_entry * std_fast
    lower_stop = ma_fast - k_stop * std_fast

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["std_fast"] = std_fast
    out["ma_slow"] = ma_slow
    out["lower_entry"] = lower_entry
    out["lower_stop"] = lower_stop
    return out


def generate_signals(df, n_ma, n_slow, k_entry, k_stop, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, n_slow, k_entry, k_stop, hold_max)

    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    lower_entry = ind["lower_entry"]
    lower_stop = ind["lower_stop"]

    tol = 0.03  # tolerancia fija de no-tendencia: 3% por debajo del marco lento

    valid = ma_fast.notna() & ma_slow.notna() & lower_entry.notna()

    no_downtrend = ma_fast >= ma_slow * (1.0 - tol)

    raw_entry = (close < lower_entry) & no_downtrend & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    ma_fast_vals = ma_fast.values
    lower_stop_vals = lower_stop.values
    raw_entry_vals = raw_entry.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_signal = False

            if valid_vals[i] and close_vals[i] > ma_fast_vals[i]:
                exit_signal = True
            elif valid_vals[i] and close_vals[i] < lower_stop_vals[i]:
                exit_signal = True
            elif bars_in_pos >= hold_max:
                exit_signal = True

            if exit_signal:
                exits[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits