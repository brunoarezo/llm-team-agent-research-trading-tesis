import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (8, 24, "int"),        # barras para el minimo previo (idea: 16 ~ 8h en 30min)
    "atr_period": (10, 30, "int"),     # periodo del ATR (idea: 20)
    "range_mult": (1.0, 2.0, "float"), # multiplo del ATR que debe superar el rango de la barra (idea: 1.5)
    "exit_lookback": (4, 16, "int"),   # barras para el maximo objetivo de salida (idea: 8)
    "max_hold": (6, 18, "int"),        # barras maximas en posicion (idea: 12)
}


def indicators(df, lookback, atr_period, range_mult, exit_lookback, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Minimo de las N barras previas a la actual (no incluye la barra actual)
    prior_low = low.rolling(lookback).min().shift(1)

    # ATR clasico (Wilder simplificado con media movil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    bar_range = high - low
    range_threshold = range_mult * atr

    # Punto medio del rango de la propia barra (dato disponible al cierre de la barra)
    mid_point = low + bar_range / 2.0

    # Maximo (high) de las exit_lookback barras previas, para detectar reversion completada
    exit_level = high.rolling(exit_lookback).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["prior_low"] = prior_low
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_threshold"] = range_threshold
    out["mid_point"] = mid_point
    out["exit_level"] = exit_level
    return out


def generate_signals(df, lookback, atr_period, range_mult, exit_lookback, max_hold):
    ind = indicators(df, lookback, atr_period, range_mult, exit_lookback, max_hold)

    low = df["low"]
    close = df["close"]

    swept = low < ind["prior_low"]                 # perfora el minimo previo (barrido de stops)
    recovered = close > ind["prior_low"]            # pero cierra por encima (mecha de recuperacion)
    wide_range = ind["bar_range"] > ind["range_threshold"]  # rango amplio (impulso de venta forzada)
    absorption = close > ind["mid_point"]            # cierra en la mitad superior del rango

    entries = (swept & recovered & wide_range & absorption).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    exit_level_arr = ind["exit_level"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar_low = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1

            target_hit = (not np.isnan(exit_level_arr[i])) and (close_arr[i] > exit_level_arr[i])
            stop_hit = close_arr[i] < entry_bar_low
            time_hit = bars_held >= max_hold

            if target_hit or stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_bar_low = low_arr[i]
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits