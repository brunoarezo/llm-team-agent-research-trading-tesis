import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (15, 30, "int"),
    "m_salida": (5, 20, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_entrada, m_salida, hold_max):
    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)

    canal_max_entrada = high_prev.rolling(window=n_entrada, min_periods=n_entrada).max()
    canal_min_salida = low_prev.rolling(window=m_salida, min_periods=m_salida).min()

    out = pd.DataFrame(index=df.index)
    out["canal_max_entrada"] = canal_max_entrada
    out["canal_min_salida"] = canal_min_salida
    out["dist_close_a_max"] = df["close"] - canal_max_entrada
    out["dist_close_a_min"] = df["close"] - canal_min_salida
    return out


def generate_signals(df, n_entrada, m_salida, hold_max):
    ind = indicators(df, n_entrada, m_salida, hold_max)

    entries_raw = df["close"] > ind["canal_max_entrada"]
    exits_channel_raw = df["close"] < ind["canal_min_salida"]

    entries_raw = entries_raw.fillna(False)
    exits_channel_raw = exits_channel_raw.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_arr = entries_raw.to_numpy()
    ex_channel_arr = exits_channel_raw.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if en_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if ex_channel_arr[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits