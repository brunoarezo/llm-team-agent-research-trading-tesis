import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (60, 250, "int"),
    "n_hi": (12, 90, "int"),
    "pb_atr": (0.5, 3.0, "float"),
    "hold": (2, 12, "int"),
}


def indicators(df, n_trend, n_hi, pb_atr, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()

    tr = (high - low)
    # ATR24 sobre las 24 barras hasta t-1 (excluye la barra actual)
    atr24 = tr.rolling(24, min_periods=24).mean().shift(1)

    # hi_prev: maximo de high de las n_hi barras ANTERIORES a t (no incluye t)
    hi_prev = high.rolling(n_hi, min_periods=n_hi).max().shift(1)

    pullback_level = hi_prev - pb_atr * atr24

    hour = df.index.hour
    tradable_hour = pd.Series(
        (hour >= 16) & (hour <= 22), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr24"] = atr24
    out["hi_prev"] = hi_prev
    out["pullback_level"] = pullback_level
    out["tradable_hour"] = tradable_hour
    out["hold"] = hold
    return out


def generate_signals(df, n_trend, n_hi, pb_atr, hold):
    close = df["close"]
    high = df["high"]
    n = len(df)

    ind = indicators(df, n_trend, n_hi, pb_atr, hold)
    sma_trend = ind["sma_trend"]
    hi_prev = ind["hi_prev"]
    pullback_level = ind["pullback_level"]
    tradable_hour = ind["tradable_hour"].to_numpy()

    hour = df.index.hour.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    sma_vals = sma_trend.to_numpy()
    hiprev_vals = hi_prev.to_numpy()
    pb_vals = pullback_level.to_numpy()

    in_position = False
    entry_idx = -1
    entry_hi_prev = np.nan

    def is_tradable(i):
        return tradable_hour[i] and hour[i] != 0

    for t in range(n):
        if not in_position:
            if not is_tradable(t):
                continue
            if np.isnan(sma_vals[t]) or np.isnan(pb_vals[t]) or np.isnan(hiprev_vals[t]):
                continue
            cond_trend = close_vals[t] > sma_vals[t]
            cond_pullback = close_vals[t] <= pb_vals[t]
            if cond_trend and cond_pullback:
                entries[t] = True
                in_position = True
                entry_idx = t
                entry_hi_prev = hiprev_vals[t]
        else:
            bars_since_entry = t - entry_idx
            recovered = (not np.isnan(entry_hi_prev)) and (close_vals[t] >= entry_hi_prev)
            time_exit = bars_since_entry >= hold

            if (recovered or time_exit) and is_tradable(t):
                exits[t] = True
                in_position = False
                entry_idx = -1
                entry_hi_prev = np.nan
            # si la condicion de salida se cumple pero la barra no es operable,
            # se difiere automaticamente: simplemente no se cierra y se reevalua
            # en la siguiente barra, cumpliendo la regla de diferir el cierre.

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits