import numpy as np
import pandas as pd

PARAM_SPACE = {
    "dia_semana_entrada": (0, 4, "int"),
    "k_barras": (2, 20, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_n": (3, 30, "int"),
}


def indicators(df, dia_semana_entrada, k_barras, hold_bars, stop_n):
    close = df["close"]
    low = df["low"]

    ret_k = close.pct_change(k_barras)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_dow = (dow == int(dia_semana_entrada))
    is_first_bar_of_day = pd.Series(df.index.date, index=df.index) != pd.Series(
        df.index.date, index=df.index
    ).shift(1)

    stop_level = low.shift(1).rolling(window=stop_n, min_periods=stop_n).min()

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["is_target_dow"] = is_target_dow.astype(int)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(int)
    out["stop_level"] = stop_level
    return out


def generate_signals(df, dia_semana_entrada, k_barras, hold_bars, stop_n):
    close = df["close"]

    ind = indicators(df, dia_semana_entrada, k_barras, hold_bars, stop_n)
    ret_k = ind["ret_k"]
    is_target_dow = ind["is_target_dow"].astype(bool)
    is_first_bar_of_day = ind["is_first_bar_of_day"].astype(bool)
    stop_level = ind["stop_level"]

    entries = is_target_dow & is_first_bar_of_day & (ret_k < 0) & ret_k.notna() & stop_level.notna()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()

    in_position = False
    pos_entry_i = -1
    pos_stop = np.nan

    exit_arr = np.zeros(n, dtype=bool)
    entry_arr = entries.to_numpy().copy()

    stop_vals = stop_level.to_numpy()

    for i in range(n):
        if in_position:
            time_exit = (i - pos_entry_i) >= hold_bars
            stop_exit = close_vals[i] < pos_stop
            if time_exit or stop_exit:
                exit_arr[i] = True
                in_position = False
                # una vez cerrada la posicion en esta barra, no reabrir
                # con una señal de entrada que caiga en la misma barra
                entry_arr[i] = False
            else:
                # mientras se mantiene la posicion, ignorar nuevas entradas
                entry_arr[i] = False
        if not in_position and entry_arr[i]:
            in_position = True
            pos_entry_i = i
            pos_stop = stop_vals[i]

    exits = pd.Series(exit_arr, index=df.index)
    entries = pd.Series(entry_arr, index=df.index)

    return entries, exits