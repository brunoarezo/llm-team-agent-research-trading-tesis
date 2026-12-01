import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "comp_n": (3, 12, "int"),
    "ref_n": (10, 40, "int"),
    "comp_mult": (0.3, 0.9, "float"),
    "exit_n": (3, 15, "int"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, comp_n, ref_n, comp_mult, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low

    # Rango medio de las comp_n barras cerradas más recientes (excluye la actual)
    range_prev = bar_range.shift(1)
    comp_avg_range = range_prev.rolling(window=comp_n, min_periods=comp_n).mean()

    # Rango medio de las ref_n barras cerradas anteriores a la ventana de contracción
    ref_avg_range = range_prev.shift(comp_n).rolling(window=ref_n, min_periods=ref_n).mean()

    contraction = comp_avg_range < (comp_mult * ref_avg_range)

    # Máximo de cierre y mínimo de cierre sobre las ventanas relevantes (solo barras cerradas)
    breakout_level = close.shift(1).rolling(window=comp_n, min_periods=comp_n).max()
    exit_level = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    hour = df.index.hour
    london_open_window = pd.Series(
        ((hour >= 8) & (hour < 11)), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["comp_avg_range"] = comp_avg_range
    out["ref_avg_range"] = ref_avg_range
    out["contraction"] = contraction.astype(float)
    out["breakout_level"] = breakout_level
    out["exit_level"] = exit_level
    out["london_open_window"] = london_open_window.astype(float)

    return out


def generate_signals(df, comp_n, ref_n, comp_mult, exit_n, hold_max):
    ind = indicators(df, comp_n, ref_n, comp_mult, exit_n, hold_max)

    close = df["close"]

    contraction = ind["contraction"].astype(bool)
    breakout_level = ind["breakout_level"]
    exit_level = ind["exit_level"]
    london_window = ind["london_open_window"].astype(bool)

    valid = contraction & breakout_level.notna() & exit_level.notna()

    entries = valid & london_window & (close > breakout_level)
    entries = entries.fillna(False)

    raw_exit = (close < exit_level).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    raw_exit_arr = raw_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if raw_exit_arr[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits