import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (5, 30, "int"),
    "n_larga": (40, 120, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_corta, n_larga, hold_max):
    close = df["close"]

    sma_corta = close.rolling(n_corta).mean()
    sma_larga = close.rolling(n_larga).mean()
    min_corta = close.rolling(n_corta).min()

    uptrend = sma_corta > sma_larga
    pullback = close < sma_corta
    no_breakdown = close > min_corta

    out = pd.DataFrame(index=df.index)
    out["sma_corta"] = sma_corta
    out["sma_larga"] = sma_larga
    out["min_corta"] = min_corta
    out["uptrend"] = uptrend.astype(float)
    out["pullback"] = pullback.astype(float)
    out["no_breakdown"] = no_breakdown.astype(float)
    return out


def generate_signals(df, n_corta, n_larga, hold_max):
    close = df["close"]

    sma_corta = close.rolling(n_corta).mean()
    sma_larga = close.rolling(n_larga).mean()
    min_corta = close.rolling(n_corta).min()

    uptrend = sma_corta > sma_larga
    pullback = close < sma_corta
    no_breakdown = close > min_corta

    entries = (uptrend & pullback & no_breakdown).fillna(False)

    recovery = (close > sma_corta).fillna(False)
    breakdown = (sma_corta < sma_larga).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    recovery_arr = recovery.to_numpy()
    breakdown_arr = breakdown.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if recovery_arr[i] or breakdown_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits