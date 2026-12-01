import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_window": (50, 200, "int"),
    "atr_window": (14, 30, "int"),
    "drawdown_atr": (1.0, 2.5, "float"),
    "hold_max": (8, 30, "int"),
}


def indicators(df, ma_window, atr_window, drawdown_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_window).mean()
    ma_shifted = ma.shift(ma_window)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_window).mean()

    drawdown = (ma - close) / atr
    ma_rising = ma > ma_shifted

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range
    close_position = close_position.fillna(0.5)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_shifted"] = ma_shifted
    out["atr"] = atr
    out["drawdown"] = drawdown
    out["ma_rising"] = ma_rising
    out["close_position"] = close_position
    return out


def generate_signals(df, ma_window, atr_window, drawdown_atr, hold_max):
    ind = indicators(df, ma_window, atr_window, drawdown_atr, hold_max)

    drawdown_ok = ind["drawdown"] > drawdown_atr
    structure_ok = ind["ma_rising"]
    stall_ok = ind["close_position"] > 0.5

    valid = ind["ma"].notna() & ind["ma_shifted"].notna() & ind["atr"].notna()

    entries = drawdown_ok & structure_ok & stall_ok & valid
    entries = entries.fillna(False)

    close = df["close"]
    above_ma = close > ind["ma"]
    above_ma = above_ma.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if above_ma.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries.iloc[i]:
                in_position = True
                bars_held = 0

    return entries, exits