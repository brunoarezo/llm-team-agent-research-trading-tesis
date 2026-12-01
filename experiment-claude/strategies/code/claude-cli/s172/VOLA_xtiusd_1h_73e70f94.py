import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (6, 22, "int"),          # A: periodo del ATR (referencia ~14)
    "vol_mult": (1.0, 1.9, "float"),       # V: multiplicador de expansion sobre ATR pasado (referencia ~1.4)
    "breakout_lookback": (10, 35, "int"),  # N: ventana de ruptura de maximos y de comparacion de ATR pasado (referencia ~20-24)
    "exit_ma_period": (5, 20, "int"),      # K: media movil de salida (referencia ~12)
    "max_hold": (15, 60, "int"),           # H: barras maximas de tenencia (referencia ~36)
}


def indicators(df, atr_period, vol_mult, breakout_lookback, exit_ma_period, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # ATR de la barra cerrada (usa solo datos hasta la barra actual)
    atr = true_range.rolling(atr_period).mean()

    # ATR de hace breakout_lookback barras, para detectar expansion tras compresion
    atr_ref = atr.shift(breakout_lookback)

    # Maximo de las ultimas breakout_lookback barras, excluyendo la barra actual
    rolling_high = high.rolling(breakout_lookback).max().shift(1)

    # Posicion del cierre dentro del rango de su propia barra (0 = low, 1 = high)
    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    # Media movil usada como condicion de salida
    exit_ma = close.rolling(exit_ma_period).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_ref": atr_ref,
            "rolling_high": rolling_high,
            "close_pos": close_pos,
            "exit_ma": exit_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, vol_mult, breakout_lookback, exit_ma_period, max_hold):
    ind = indicators(df, atr_period, vol_mult, breakout_lookback, exit_ma_period, max_hold)
    close = df["close"]

    raw_entry = (
        (ind["atr"] > vol_mult * ind["atr_ref"])
        & (close > ind["rolling_high"])
        & (ind["close_pos"] > 0.66)
    ).fillna(False)

    exit_ma_cond = (close < ind["exit_ma"]).fillna(False)

    raw_entry_arr = raw_entry.to_numpy()
    exit_ma_arr = exit_ma_cond.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_ma_arr[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if not in_position and raw_entry_arr[i]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits