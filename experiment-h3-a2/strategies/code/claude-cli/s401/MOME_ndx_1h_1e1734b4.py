import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 120, "int"),
    "trend_ma": (150, 450, "int"),
    "hold_bars": (5, 35, "int"),
    "exit_ma": (10, 80, "int"),
}


def indicators(df, lookback, trend_ma, hold_bars, exit_ma):
    close = df["close"]
    high = df["high"]

    # Máximo de las lookback barras previas, sin incluir la actual.
    prior_high_max = high.shift(1).rolling(window=lookback, min_periods=lookback).max()

    # Media de largo plazo para filtrar la tendencia.
    trend_sma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    # Media corta para la salida anticipada.
    exit_sma = close.rolling(window=exit_ma, min_periods=exit_ma).mean()

    breakout_strength = close - prior_high_max
    trend_gap = close - trend_sma
    exit_gap = close - exit_sma

    out = pd.DataFrame(
        {
            "prior_high_max": prior_high_max,
            "trend_sma": trend_sma,
            "exit_sma": exit_sma,
            "breakout_strength": breakout_strength,
            "trend_gap": trend_gap,
            "exit_gap": exit_gap,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, trend_ma, hold_bars, exit_ma):
    close = df["close"]
    ind = indicators(df, lookback, trend_ma, hold_bars, exit_ma)

    breakout = close > ind["prior_high_max"]
    trend_ok = close > ind["trend_sma"]

    entries = (breakout & trend_ok).fillna(False)
    exit_trigger = (close < ind["exit_sma"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_trigger_arr = exit_trigger.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if bars_in_trade >= hold_bars or exit_trigger_arr[i]:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits