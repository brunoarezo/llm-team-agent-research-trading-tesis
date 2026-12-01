import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (100, 300, "int"),
    "ma_short": (10, 50, "int"),
    "act_win": (5, 30, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_long, ma_short, act_win, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma_long = close.rolling(ma_long).mean()
    sma_short = close.rolling(ma_short).mean()

    act_recent = volume.rolling(act_win).mean()
    act_prior = volume.rolling(act_win).mean().shift(act_win)

    trend_up = close > sma_long
    pullback = close < sma_short
    activity_declining = act_recent < act_prior

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_short"] = sma_short
    out["act_recent"] = act_recent
    out["act_prior"] = act_prior
    out["trend_up"] = trend_up.astype(float)
    out["pullback"] = pullback.astype(float)
    out["activity_declining"] = activity_declining.astype(float)

    return out


def generate_signals(df, ma_long, ma_short, act_win, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma_long = close.rolling(ma_long).mean()
    sma_short = close.rolling(ma_short).mean()

    act_recent = volume.rolling(act_win).mean()
    act_prior = volume.rolling(act_win).mean().shift(act_win)

    trend_up = close > sma_long
    pullback = close < sma_short
    activity_declining = act_recent < act_prior

    entries = (trend_up & pullback & activity_declining).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    recovered = (close > sma_short).fillna(False)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if recovered.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries.iloc[i]:
            in_position = True
            bars_held = 0

    return entries, exits