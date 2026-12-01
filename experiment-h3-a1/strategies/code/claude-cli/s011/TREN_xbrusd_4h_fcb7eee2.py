import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (400, 1100, "int"),
    "ma_bars": (100, 500, "int"),
}


def indicators(df, lookback_bars, ma_bars):
    close = df["close"]
    close_lag = close.shift(lookback_bars)
    momentum = close - close_lag
    sma = close.rolling(window=ma_bars, min_periods=ma_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["close_lag"] = close_lag
    out["momentum"] = momentum
    out["sma"] = sma
    out["above_sma"] = close - sma
    return out


def generate_signals(df, lookback_bars, ma_bars):
    close = df["close"]
    ind = indicators(df, lookback_bars, ma_bars)

    momentum_positive = ind["momentum"] > 0
    above_sma = close > ind["sma"]

    long_condition = (momentum_positive & above_sma).fillna(False)
    exit_condition = (~momentum_positive | ~above_sma).fillna(False)

    entries = long_condition.shift(1).fillna(False).astype(bool)
    exits = exit_condition.shift(1).fillna(False).astype(bool)

    return entries, exits