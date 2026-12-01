import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 100, "int"),
    "exit_lookback": (5, 35, "int"),
    "range_rank_k": (3, 35, "int"),
    "hold_max": (10, 150, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, lookback, exit_lookback, range_rank_k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    true_range = _true_range(df)

    # Canal superior: máximo de los `lookback` máximos previos, excluyendo la barra actual.
    upper_channel = high.shift(1).rolling(window=lookback, min_periods=lookback).max()

    # Canal inferior de salida: mínimo de los `exit_lookback` mínimos previos, excluyendo la barra actual.
    lower_channel = low.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()

    # Rango móvil máximo de las últimas `range_rank_k` barras (incluye la barra actual, sin futuro).
    rolling_max_range = true_range.rolling(window=range_rank_k, min_periods=range_rank_k).max()

    # Señal continua: 1.0 si la barra actual tiene el mayor rango de la ventana, si no 0.0
    is_widest_range = (true_range >= rolling_max_range).astype(float)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "upper_channel": upper_channel,
            "lower_channel": lower_channel,
            "rolling_max_range": rolling_max_range,
            "is_widest_range": is_widest_range,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, exit_lookback, range_rank_k, hold_max):
    ind = indicators(df, lookback, exit_lookback, range_rank_k, hold_max)

    close = df["close"].to_numpy()
    upper = ind["upper_channel"].to_numpy()
    lower = ind["lower_channel"].to_numpy()
    tr = ind["true_range"].to_numpy()
    rmax = ind["rolling_max_range"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for t in range(n):
        if np.isnan(upper[t]) or np.isnan(lower[t]) or np.isnan(rmax[t]):
            continue

        if not in_position:
            breakout = close[t] > upper[t]
            widest_range = tr[t] >= rmax[t]
            if breakout and widest_range:
                entries[t] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            channel_break = close[t] < lower[t]
            time_stop = bars_held >= hold_max
            if channel_break or time_stop:
                exits[t] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits