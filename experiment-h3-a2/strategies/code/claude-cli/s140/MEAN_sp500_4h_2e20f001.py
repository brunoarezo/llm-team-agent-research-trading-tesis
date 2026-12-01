import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (100, 400, "int"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, sma_n, hold_max):
    close = df["close"]
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    down1 = close < close.shift(1)
    down2 = close.shift(1) < close.shift(2)
    two_down = down1 & down2

    above_sma = close > sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["above_sma"] = above_sma.astype(float)
    out["two_down_closes"] = two_down.astype(float)
    out["close_gt_prev"] = (close > close.shift(1)).astype(float)
    return out


def generate_signals(df, sma_n, hold_max):
    close = df["close"]
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    down1 = close < close.shift(1)
    down2 = close.shift(1) < close.shift(2)
    two_down = down1 & down2
    above_sma = close > sma

    setup = two_down & above_sma

    entries = setup.shift(1).fillna(False)
    entries = entries.astype(bool)

    up_close = close > close.shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = bool(up_close.iloc[i]) or (bars_held >= hold_max)
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

        if not in_position and bool(entries.iloc[i]):
            in_position = True
            bars_held = 0

    entries = entries & ~entries.shift(1).fillna(False).astype(bool) | entries
    return entries, exits