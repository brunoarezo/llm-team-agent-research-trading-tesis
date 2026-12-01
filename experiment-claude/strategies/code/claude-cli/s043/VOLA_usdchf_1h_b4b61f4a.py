import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "r_mult": (1.3, 3.0, "float"),
    "lower_third": (0.2, 0.45, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, atr_n, r_mult, lower_third, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_avg = tr.rolling(atr_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    is_shock_bar = (tr > r_mult * atr_avg) & (close_pos_in_range < lower_third)
    shock_midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_avg"] = atr_avg
    out["close_pos_in_range"] = close_pos_in_range
    out["is_shock_bar"] = is_shock_bar.astype(float)
    out["shock_midpoint"] = shock_midpoint
    out["open"] = open_
    out["close"] = close
    out["low"] = low
    return out


def generate_signals(df, atr_n, r_mult, lower_third, hold_bars):
    ind = indicators(df, atr_n, r_mult, lower_third, hold_bars)

    is_shock_bar = ind["is_shock_bar"] > 0.5
    shock_low = ind["low"]
    shock_midpoint = ind["shock_midpoint"]
    close = ind["close"]
    open_ = ind["open"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Estado: barra i-1 = shock bar (candidata), barra i = confirmación,
    # entrada en barra i+1. Todo evaluado con datos ya cerrados hasta i.
    shock_bar_flag = is_shock_bar.to_numpy()
    shock_low_arr = shock_low.to_numpy()
    shock_mid_arr = shock_midpoint.to_numpy()
    close_arr = close.to_numpy()
    open_arr = open_.to_numpy()
    low_arr = df["low"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    active_target_mid = None
    active_entry_idx = None
    in_position = False

    for i in range(2, n):
        prev_idx = i - 1  # barra i (confirmación) usa i-1 como shock candidata
        shock_idx = i - 2

        # Gestión de posición abierta
        if in_position:
            bars_held = i - active_entry_idx
            if close_arr[i - 1] > active_target_mid or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                active_target_mid = None
                active_entry_idx = None
            continue

        if shock_bar_flag[shock_idx]:
            confirm_no_new_low = low_arr[prev_idx] >= shock_low_arr[shock_idx]
            confirm_close_up = close_arr[prev_idx] > open_arr[prev_idx]
            if confirm_no_new_low and confirm_close_up:
                entries_arr[i] = True
                in_position = True
                active_entry_idx = i
                active_target_mid = shock_mid_arr[shock_idx]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits