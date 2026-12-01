import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 60, "int"),
    "n_salida": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, n_entrada, n_salida, hold_max):
    n_entrada = int(n_entrada)
    n_salida = int(n_salida)

    high_prev = df["high"].shift(1)
    low_prev = df["low"].shift(1)

    canal_alto_entrada = high_prev.rolling(window=n_entrada, min_periods=n_entrada).max()
    canal_bajo_salida = low_prev.rolling(window=n_salida, min_periods=n_salida).min()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["canal_bajo_salida"] = canal_bajo_salida
    out["close"] = df["close"]
    return out


def generate_signals(df, n_entrada, n_salida, hold_max):
    n_entrada = int(n_entrada)
    n_salida = int(n_salida)
    hold_max = int(hold_max)

    ind = indicators(df, n_entrada, n_salida, hold_max)
    close = df["close"]

    raw_entries = close > ind["canal_alto_entrada"]
    raw_exits_breakdown = close < ind["canal_bajo_salida"]

    raw_entries = raw_entries.fillna(False)
    raw_exits_breakdown = raw_exits_breakdown.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = raw_entries.to_numpy()
    exits_breakdown_arr = raw_exits_breakdown.to_numpy()
    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exits_breakdown_arr[i] or bars_in_position >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits