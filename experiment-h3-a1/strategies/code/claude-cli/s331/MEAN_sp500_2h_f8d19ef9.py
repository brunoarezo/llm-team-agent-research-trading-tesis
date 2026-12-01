import pandas as pd
import numpy as np

PARAM_SPACE = {
    "len_ma": (10, 30, "int"),
    "len_trend": (30, 120, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, len_ma, len_trend, k_sigma, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(len_ma).mean()
    std = close.rolling(len_ma).std()
    lower_band = sma - k_sigma * std
    sma_trend = close.rolling(len_trend).mean()

    eps = 1e-9
    close_position = (close - low) / (high - low + eps)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["sma_trend"] = sma_trend
    out["close_position"] = close_position
    out["deviation"] = close - lower_band
    return out


def generate_signals(df, len_ma, len_trend, k_sigma, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, len_ma, len_trend, k_sigma, hold_max)
    sma = ind["sma"]
    lower_band = ind["lower_band"]
    sma_trend = ind["sma_trend"]
    close_position = ind["close_position"]

    cond_oversold = close < lower_band
    cond_confirm = (close > open_) | (close_position >= 0.5)
    cond_trend = close > sma_trend

    entries = cond_oversold & cond_confirm & cond_trend
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            reverted = close.iloc[i] >= sma.iloc[i] if not pd.isna(sma.iloc[i]) else False
            timed_out = bars_held >= hold_max
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries.iloc[i]:
            in_position = True
            entry_idx = i
            entries.iloc[i] = True
        elif in_position and entry_idx == i:
            pass
        else:
            entries.iloc[i] = False

    return entries, exits