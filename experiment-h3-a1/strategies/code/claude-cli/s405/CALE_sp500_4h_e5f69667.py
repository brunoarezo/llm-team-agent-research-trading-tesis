import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "rango_bars": (10, 30, "int"),
    "umbral_posicion": (0.15, 0.6, "float"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, dia_entrada, rango_bars, umbral_posicion, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rolling_high = high.rolling(rango_bars).max().shift(1)
    rolling_low = low.rolling(rango_bars).min().shift(1)
    rolling_mean = close.rolling(rango_bars).mean().shift(1)

    prev_close = close.shift(1)

    rango = rolling_high - rolling_low
    posicion = (prev_close - rolling_low) / rango.replace(0, np.nan)

    dow = df.index.dayofweek

    out = pd.DataFrame(index=df.index)
    out["posicion_rango"] = posicion
    out["rolling_mean"] = rolling_mean
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["dayofweek"] = dow
    return out


def generate_signals(df, dia_entrada, rango_bars, umbral_posicion, hold_bars):
    ind = indicators(df, dia_entrada, rango_bars, umbral_posicion, hold_bars)

    posicion = ind["posicion_rango"]
    rolling_mean = ind["rolling_mean"]
    dow = ind["dayofweek"]

    es_dia = dow <= dia_entrada

    cond_entrada = es_dia & (posicion < umbral_posicion) & posicion.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(cond_entrada.values)[0]
    close_vals = df["close"].values
    mean_vals = rolling_mean.values

    in_position = False
    exit_target = -1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                entries_arr[i] = True
                in_position = True
                exit_target = i + hold_bars
        else:
            revert = (not np.isnan(mean_vals[i])) and close_vals[i] > mean_vals[i]
            if i >= exit_target or revert:
                exits_arr[i] = True
                in_position = False
                exit_target = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits