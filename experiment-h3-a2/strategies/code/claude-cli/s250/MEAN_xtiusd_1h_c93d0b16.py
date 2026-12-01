import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_ma": (100, 300, "int"),
    "pullback_n": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "atr_k": (0.5, 2.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, trend_ma, pullback_n, atr_n, atr_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_mean = close.rolling(trend_ma, min_periods=trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Máximo de las pullback_n barras PREVIAS a la actual (sin incluirla).
    rolling_high_prev = high.shift(1).rolling(pullback_n, min_periods=pullback_n).max()

    retracement = rolling_high_prev - close
    retracement_in_atr = retracement / atr

    uptrend = close > trend_mean

    out = pd.DataFrame(
        {
            "trend_mean": trend_mean,
            "atr": atr,
            "rolling_high_prev": rolling_high_prev,
            "retracement": retracement,
            "retracement_in_atr": retracement_in_atr,
            "uptrend": uptrend.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_ma, pullback_n, atr_n, atr_k, hold_max):
    close = df["close"]
    ind = indicators(df, trend_ma, pullback_n, atr_n, atr_k, hold_max)

    trend_mean = ind["trend_mean"]
    rolling_high_prev = ind["rolling_high_prev"]
    retracement_in_atr = ind["retracement_in_atr"]
    uptrend = ind["uptrend"] > 0.5

    valid = trend_mean.notna() & rolling_high_prev.notna() & retracement_in_atr.notna()

    entry_condition = valid & uptrend & (retracement_in_atr >= atr_k)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    target_level = np.nan
    entry_i = -1

    entry_cond_arr = entry_condition.values
    close_arr = close.values
    trend_mean_arr = trend_mean.values
    rolling_high_prev_arr = rolling_high_prev.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            structural_break = (
                not math.isnan(trend_mean_arr[i]) and close_arr[i] < trend_mean_arr[i]
            )
            recovered = (
                not math.isnan(target_level) and close_arr[i] >= target_level
            )
            timed_out = bars_in_trade >= hold_max

            if structural_break or recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                target_level = np.nan
                entry_i = -1
            continue

        # Señal calculada con el close de la barra i (ya cerrada); la entrada
        # se ejecuta en la apertura de la barra i+1, marcada aquí en i+1.
        if entry_cond_arr[i] and i + 1 < n:
            entries.iloc[i + 1] = True
            in_position = True
            bars_in_trade = 0
            target_level = rolling_high_prev_arr[i]
            entry_i = i + 1

    return entries, exits