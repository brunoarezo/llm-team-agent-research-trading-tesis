import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "er_n": (5, 30, "int"),
    "er_min": (0.2, 0.7, "float"),
    "salida_n": (5, 40, "int"),
    "hold_max": (10, 90, "int"),
}


def indicators(df, lookback, er_n, er_min, salida_n, hold_max):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    # Máximo de las lookback barras previas (excluye la barra actual)
    prior_high_max = high.shift(1).rolling(window=lookback, min_periods=lookback).max()

    # Mínimo de las salida_n barras previas (excluye la barra actual)
    prior_low_min = low.shift(1).rolling(window=salida_n, min_periods=salida_n).min()

    # Efficiency Ratio de Kaufman
    net_change = (close - close.shift(er_n)).abs()
    path_sum = close.diff().abs().rolling(window=er_n, min_periods=er_n).sum()
    er = net_change / path_sum.replace(0.0, np.nan)
    er = er.fillna(0.0)

    breakout_raw = close - prior_high_max
    exit_raw = close - prior_low_min

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["prior_low_min"] = prior_low_min
    out["efficiency_ratio"] = er
    out["breakout_raw"] = breakout_raw
    out["exit_raw"] = exit_raw
    return out


def generate_signals(df, lookback, er_n, er_min, salida_n, hold_max):
    ind = indicators(df, lookback, er_n, er_min, salida_n, hold_max)
    close = df["close"]

    breakout = close > ind["prior_high_max"]
    quality = ind["efficiency_ratio"] >= er_min

    entries_raw = (breakout & quality).fillna(False)

    exit_trailing = (close < ind["prior_low_min"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    exit_trailing_arr = exit_trailing.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_trailing_arr[i] or bars_in_trade >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits