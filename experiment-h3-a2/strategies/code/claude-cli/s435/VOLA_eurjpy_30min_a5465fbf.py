import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bb_len": (10, 100, "int"),
    "bb_mult": (1.0, 3.5, "float"),
    "bw_lookback": (20, 500, "int"),
    "max_hold": (4, 120, "int"),
}


def indicators(df, bb_len, bb_mult, bw_lookback, max_hold):
    close = df["close"]

    sma = close.rolling(bb_len, min_periods=bb_len).mean()
    std = close.rolling(bb_len, min_periods=bb_len).std()
    upper = sma + bb_mult * std
    lower = sma - bb_mult * std
    bandwidth = (upper - lower) / sma

    # Anchura de bandas previa (sin incluir la barra actual) y su mínimo
    # móvil: evita la contradicción de exigir que la propia barra de
    # quiebre sea simultáneamente la de mínima anchura (el quiebre expande
    # la desviación típica de esa misma barra).
    bw_prev = bandwidth.shift(1)
    bw_rolling_min = bw_prev.rolling(bw_lookback, min_periods=bw_lookback).min()

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "upper": upper,
            "lower": lower,
            "bandwidth": bandwidth,
            "bandwidth_prev": bw_prev,
            "bandwidth_prev_min": bw_rolling_min,
        },
        index=df.index,
    )
    # bw_lookback y max_hold no generan columnas propias adicionales, pero
    # se declaran para mantener la firma idéntica a generate_signals.
    return out


def generate_signals(df, bb_len, bb_mult, bw_lookback, max_hold):
    ind = indicators(df, bb_len, bb_mult, bw_lookback, max_hold)
    close = df["close"]

    sma = ind["sma"]
    upper = ind["upper"]
    bw_prev = ind["bandwidth_prev"]
    bw_prev_min = ind["bandwidth_prev_min"]

    # Compresión extrema confirmada en la barra anterior (bar t-1 fue el
    # mínimo de anchura de las últimas bw_lookback barras) + el cierre de
    # la barra actual quiebra la banda superior calculada con datos hasta
    # la barra actual (sin usar información futura).
    squeeze = (bw_prev <= bw_prev_min).fillna(False)
    breakout = (close > upper).fillna(False)
    entry_cond = (squeeze & breakout).to_numpy()

    sma_exit_cond = (close < sma).fillna(False).to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_arr = entries.to_numpy().copy()
    exits_arr = exits.to_numpy().copy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if sma_exit_cond[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits