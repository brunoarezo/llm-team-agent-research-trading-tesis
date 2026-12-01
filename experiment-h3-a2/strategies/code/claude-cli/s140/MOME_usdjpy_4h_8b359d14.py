import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 40, "int"),
    "n_trend": (10, 200, "int"),
    "hold_max": (3, 60, "int"),
}


def indicators(df, k, n_trend, hold_max):
    close = df["close"]

    momentum = close / close.shift(k) - 1.0
    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["sma_trend"] = sma_trend
    out["dist_to_trend"] = close - sma_trend
    return out


def generate_signals(df, k, n_trend, hold_max):
    close = df["close"]

    ind = indicators(df, k, n_trend, hold_max)
    momentum = ind["momentum"]
    sma_trend = ind["sma_trend"]

    momentum_up = momentum > 0
    momentum_down = momentum < 0
    trend_ok = close > sma_trend

    raw_entry = (momentum_up & trend_ok).fillna(False)
    raw_exit_signal = momentum_down.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if raw_exit_signal.iloc[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits