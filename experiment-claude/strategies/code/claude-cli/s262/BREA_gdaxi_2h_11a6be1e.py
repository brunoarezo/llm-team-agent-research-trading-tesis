import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "pos_cierre": (0.5, 0.9, "float"),
    "n_salida": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_canal, pos_cierre, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las n_canal barras previas, excluyendo la barra actual
    rolling_high = high.rolling(window=n_canal, min_periods=n_canal).max().shift(1)

    # Mínimo de las n_salida barras previas, excluyendo la barra actual
    rolling_low = low.rolling(window=n_salida, min_periods=n_salida).min().shift(1)

    # Posición del cierre dentro del rango de la propia barra
    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range

    breakout_level = rolling_high
    exit_level = rolling_low

    out = pd.DataFrame(
        {
            "rolling_high": rolling_high,
            "rolling_low": rolling_low,
            "close_position": close_position,
            "breakout_level": breakout_level,
            "exit_level": exit_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_canal, pos_cierre, n_salida, hold_max):
    ind = indicators(df, n_canal, pos_cierre, n_salida, hold_max)
    close = df["close"]

    raw_entry = (close > ind["breakout_level"]) & (ind["close_position"] > pos_cierre)
    raw_exit_level = close < ind["exit_level"]

    raw_entry = raw_entry.fillna(False)
    raw_exit_level = raw_exit_level.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = raw_entry.to_numpy()
    exit_level_vals = raw_exit_level.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_level_vals[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits