import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_rng": (6, 16, "int"),
    "w_cls": (4, 12, "int"),
    "hold_max": (8, 28, "int"),
    "w_exit": (3, 8, "int"),
}


def indicators(df, w_rng, w_cls, hold_max, w_exit):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [high, prev_close], axis=1
    ).max(axis=1) - pd.concat([low, prev_close], axis=1).min(axis=1)

    # maximo TR estrictamente anterior en la ventana [t-w_rng, t-1]
    max_tr_prev_window = tr.shift(1).rolling(window=w_rng, min_periods=w_rng).max()

    # minimo close estrictamente anterior en la ventana [t-w_cls, t-1]
    min_close_prev_window = close.shift(1).rolling(window=w_cls, min_periods=w_cls).min()

    # maximo close estrictamente anterior en la ventana [t-w_exit, t-1] (para la salida)
    max_close_prev_exit_window = close.shift(1).rolling(window=w_exit, min_periods=w_exit).max()

    is_max_tr = tr > max_tr_prev_window
    is_bearish = close < df["open"]
    is_lowest_close = close < min_close_prev_window

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["max_tr_prev_window"] = max_tr_prev_window
    out["min_close_prev_window"] = min_close_prev_window
    out["max_close_prev_exit_window"] = max_close_prev_exit_window
    out["is_max_tr"] = is_max_tr
    out["is_bearish"] = is_bearish
    out["is_lowest_close"] = is_lowest_close
    return out


def generate_signals(df, w_rng, w_cls, hold_max, w_exit):
    close = df["close"]
    n = len(df)

    ind = indicators(df, w_rng, w_cls, hold_max, w_exit)

    is_midnight = df.index.hour == 0

    entry_condition = (
        ind["is_max_tr"]
        & ind["is_bearish"]
        & ind["is_lowest_close"]
        & (~is_midnight)
    )

    max_close_exit = ind["max_close_prev_exit_window"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    entry_cond_vals = entry_condition.values
    max_close_exit_vals = max_close_exit.values
    is_midnight_vals = is_midnight

    in_position = False
    entry_idx = -1
    i = 0
    while i < n:
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_since_entry = i - entry_idx
            if bars_since_entry >= 1:
                target_cond = (not np.isnan(max_close_exit_vals[i])) and (
                    close_vals[i] > max_close_exit_vals[i]
                )
                time_cond = bars_since_entry >= hold_max
                if target_cond or time_cond:
                    exit_i = i
                    # si la barra de salida es medianoche, posponer al cierre
                    # de la barra siguiente (04:00)
                    if is_midnight_vals[exit_i] and exit_i + 1 < n:
                        exit_i = exit_i + 1
                    if exit_i < n:
                        exits.iloc[exit_i] = True
                        in_position = False
                        i = exit_i
        i += 1

    return entries, exits