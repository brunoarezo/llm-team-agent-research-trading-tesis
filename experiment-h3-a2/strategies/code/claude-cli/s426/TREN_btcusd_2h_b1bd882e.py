import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sign_window": (10, 60, "int"),
    "entry_frac": (0.5, 0.75, "float"),
    "exit_frac": (0.35, 0.55, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, sign_window, entry_frac, exit_frac, hold_max):
    close = df["close"]
    prev_close = close.shift(1)

    up = (close > prev_close).astype(float)
    # fraccion de cierres al alza en la ventana de sign_window barras (cerradas)
    breadth = up.rolling(window=sign_window, min_periods=sign_window).mean()

    # mediana de los cierres de la ventana (solo pasado y presente)
    median_close = close.rolling(window=sign_window, min_periods=sign_window).median()

    out = pd.DataFrame(index=df.index)
    out["breadth"] = breadth
    out["median_close"] = median_close
    out["close"] = close
    return out


def generate_signals(df, sign_window, entry_frac, exit_frac, hold_max):
    ind = indicators(df, sign_window, entry_frac, exit_frac, hold_max)
    breadth = ind["breadth"]
    median_close = ind["median_close"]
    close = ind["close"]

    valid = breadth.notna() & median_close.notna()

    breadth_prev = breadth.shift(1)

    cross_up = valid & (breadth_prev <= entry_frac) & (breadth > entry_frac)
    level_confirm = close > median_close
    entry_signal = cross_up & level_confirm

    exit_breadth = valid & (breadth < exit_frac)
    exit_level = valid & (close < median_close)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_arr = entry_signal.to_numpy()
    exit_b_arr = exit_breadth.to_numpy()
    exit_l_arr = exit_level.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            should_exit = exit_b_arr[i] or exit_l_arr[i] or (bars_held >= hold_max)
            if should_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits