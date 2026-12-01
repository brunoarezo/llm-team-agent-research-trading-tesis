import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "k_exit": (0.0, 1.5, "float"),
    "n_down": (3, 15, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, k_entry, k_exit, n_down, hold_max):
    close = df["close"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std()

    lower_entry = sma - k_entry * std
    lower_exit = sma - k_exit * std

    # Retorno acumulado de las ultimas n_down barras, usando solo datos pasados
    # (shift positivo trae valores anteriores, nunca futuros).
    ret_n_down = close / close.shift(n_down) - 1.0

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "lower_entry": lower_entry,
            "lower_exit": lower_exit,
            "ret_n_down": ret_n_down,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k_entry, k_exit, n_down, hold_max):
    ind = indicators(df, ma_n, k_entry, k_exit, n_down, hold_max)
    close = df["close"]

    valid = ~(ind["sma"].isna() | ind["std"].isna() | ind["ret_n_down"].isna())

    # Condicion de sobreextension bajista + confirmacion de impulso previo
    raw_entry = (close < ind["lower_entry"]) & (ind["ret_n_down"] < 0.0) & valid
    # Condicion de retorno hacia la banda interior
    raw_exit = close > ind["lower_exit"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = raw_entry.to_numpy()
    exit_vals = raw_exit.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_vals[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits