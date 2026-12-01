import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_larga": (100, 400, "int"),
    "n_corta": (10, 60, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_larga, n_corta, k_banda, hold_max):
    close = df["close"]

    sma_larga = close.rolling(n_larga).mean()
    sma_corta = close.rolling(n_corta).mean()

    returns = close.pct_change()
    rolling_std = returns.rolling(n_corta).std()

    lower_band = sma_corta - k_banda * rolling_std * close

    out = pd.DataFrame(
        {
            "sma_larga": sma_larga,
            "sma_corta": sma_corta,
            "rolling_std": rolling_std,
            "lower_band": lower_band,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_larga, n_corta, k_banda, hold_max):
    ind = indicators(df, n_larga, n_corta, k_banda, hold_max)
    close = df["close"]

    regime_up = close > ind["sma_larga"]
    pullback = close < ind["lower_band"]
    raw_entry = (regime_up & pullback).fillna(False).to_numpy()

    recovery = (close > ind["sma_corta"]).fillna(False).to_numpy()
    regime_loss = (close < ind["sma_larga"]).fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                in_position = True
                bars_in_position = 0
                entries_arr[i] = True
        else:
            bars_in_position += 1
            if recovery[i] or regime_loss[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits