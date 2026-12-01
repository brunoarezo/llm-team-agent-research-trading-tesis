import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "comp_n": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hi_lo = df["high"] - df["low"]
    hi_pc = (df["high"] - prev_close).abs()
    lo_pc = (df["low"] - prev_close).abs()
    tr = pd.concat([hi_lo, hi_pc, lo_pc], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, comp_n, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Mínimo del ATR en las últimas comp_n barras (incluye la actual, ya cerrada)
    atr_roll_min = atr.rolling(comp_n, min_periods=comp_n).min()
    is_compression = atr <= atr_roll_min

    # Máximo y mínimo de cierres previos (excluye la barra actual: uso de shift(1))
    prior_close = df["close"].shift(1)
    breakout_level = prior_close.rolling(comp_n, min_periods=comp_n).max()
    exit_level = prior_close.rolling(atr_n, min_periods=atr_n).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_roll_min"] = atr_roll_min
    out["is_compression"] = is_compression.astype(float)
    out["breakout_level"] = breakout_level
    out["exit_level"] = exit_level
    return out


def generate_signals(df, atr_n, comp_n, hold_max):
    ind = indicators(df, atr_n, comp_n, hold_max)

    is_compression = ind["is_compression"].astype(bool)
    breakout_level = ind["breakout_level"]
    exit_level = ind["exit_level"]

    close = df["close"]

    raw_entry = is_compression & (close > breakout_level)
    raw_exit = close < exit_level

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_vals = raw_entry.values
    exit_vals = raw_exit.values
    valid_vals = (~breakout_level.isna() & ~exit_level.isna()).values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not valid_vals[i]:
            continue
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits