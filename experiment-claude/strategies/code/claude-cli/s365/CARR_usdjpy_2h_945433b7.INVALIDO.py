import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (50, 300, "int"),
    "pullback_len": (5, 40, "int"),
    "drop_pct": (0.01, 0.08, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, trend_len, pullback_len, drop_pct, hold_max):
    close = df["close"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    # Máximo rodante de las barras ANTERIORES a la actual (excluye la barra
    # en curso para no comparar el cierre contra sí mismo).
    roll_max_prev = close.shift(1).rolling(pullback_len, min_periods=pullback_len).max()

    pullback_threshold = roll_max_prev * (1.0 - drop_pct)
    dist_to_threshold = close - pullback_threshold
    dist_to_sma = close - sma_trend

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["roll_max_prev"] = roll_max_prev
    out["pullback_threshold"] = pullback_threshold
    out["dist_to_threshold"] = dist_to_threshold
    out["dist_to_sma"] = dist_to_sma
    return out


def generate_signals(df, trend_len, pullback_len, drop_pct, hold_max):
    close = df["close"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()
    roll_max_prev = close.shift(1).rolling(pullback_len, min_periods=pullback_len).max()
    pullback_threshold = roll_max_prev * (1.0 - drop_pct)

    regime_up = close > sma_trend
    pullback = close < pullback_threshold
    bounce_confirm = close > close.shift(1)

    entries = (regime_up & pullback & bounce_confirm).fillna(False)

    recover = close > roll_max_prev
    regime_broken = close < sma_trend
    exits_signal = (recover | regime_broken).fillna(False)

    entries_arr = entries.to_numpy()
    exits_arr = exits_signal.to_numpy(copy=True)

    in_position = False
    bars_in_trade = 0
    n = len(df)
    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if bars_in_trade >= hold_max:
                exits_arr[i] = True

        if entries_arr[i] and not in_position:
            in_position = True
            bars_in_trade = 0

        if exits_arr[i] and in_position:
            in_position = False

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits