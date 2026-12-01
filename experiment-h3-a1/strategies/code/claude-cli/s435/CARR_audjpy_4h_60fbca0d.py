import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (100, 400, "int"),
    "hold_bars": (12, 48, "int"),
    "stop_atr": (1.5, 4.0, "float"),
    "atr_window": (14, 60, "int"),
}


def indicators(df, ma_long, hold_bars, stop_atr, atr_window):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=ma_long, min_periods=ma_long).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()

    stop_line = ma - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma
    out["atr"] = atr
    out["stop_line"] = stop_line
    out["above_ma"] = (close > ma).astype(float)
    return out


def generate_signals(df, ma_long, hold_bars, stop_atr, atr_window):
    close = df["close"]
    ind = indicators(df, ma_long, hold_bars, stop_atr, atr_window)
    ma = ind["ma_long"]
    stop_line = ind["stop_line"]

    above_ma = close > ma
    valid = ma.notna() & stop_line.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    above_vals = above_ma.values
    stop_vals = stop_line.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            if valid_vals[i] and above_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            hit_time_exit = bars_in_trade >= hold_bars
            hit_tail_exit = valid_vals[i] and (close_vals[i] < stop_vals[i])
            if hit_time_exit or hit_tail_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits