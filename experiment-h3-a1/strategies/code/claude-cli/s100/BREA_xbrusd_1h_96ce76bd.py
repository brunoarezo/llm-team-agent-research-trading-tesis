import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (20, 60, "int"),
    "tendencia_n": (100, 300, "int"),
    "salida_n": (10, 40, "int"),
    "hold_max": (50, 400, "int"),
}


def indicators(df, canal_n, tendencia_n, salida_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_max = high.shift(1).rolling(window=canal_n, min_periods=canal_n).max()
    canal_min = low.shift(1).rolling(window=salida_n, min_periods=salida_n).min()
    media_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min
    out["media_tendencia"] = media_tendencia
    out["dist_ruptura"] = close - canal_max
    out["dist_tendencia"] = close - media_tendencia
    return out


def generate_signals(df, canal_n, tendencia_n, salida_n, hold_max):
    close = df["close"]

    ind = indicators(df, canal_n, tendencia_n, salida_n, hold_max)
    canal_max = ind["canal_max"]
    canal_min_salida = ind["canal_min_salida"]
    media_tendencia = ind["media_tendencia"]

    raw_entry = (close > canal_max) & (close > media_tendencia)
    raw_exit_channel = close < canal_min_salida

    valid = canal_max.notna() & media_tendencia.notna() & canal_min_salida.notna()
    raw_entry = raw_entry & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_arr = raw_entry.to_numpy()
    exit_channel_arr = raw_exit_channel.to_numpy()
    valid_arr = valid.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if valid_arr[i] and entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_channel_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits