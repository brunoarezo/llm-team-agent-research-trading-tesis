import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 70, "int"),
    "atr_len": (8, 45, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "target_atr": (2.0, 10.0, "float"),
    "max_hold": (10, 60, "int"),
}


def indicators(df, lookback, atr_len, stop_atr, target_atr, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    donchian_high_prev = high.rolling(lookback).max().shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()

    breakout_dist = close - donchian_high_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["atr"] = atr
    out["breakout_dist"] = breakout_dist
    return out


def generate_signals(df, lookback, atr_len, stop_atr, target_atr, max_hold):
    close = df["close"]
    ind = indicators(df, lookback, atr_len, stop_atr, target_atr, max_hold)
    donchian_high_prev = ind["donchian_high_prev"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = donchian_high_prev.notna() & atr.notna()
    breakout = valid & (close > donchian_high_prev)

    close_arr = close.to_numpy()
    breakout_arr = breakout.to_numpy()
    atr_arr = atr.to_numpy()

    in_position = False
    entry_price = 0.0
    stop_price = 0.0
    target_price = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_arr[i]
            hit_stop = c < stop_price
            hit_target = c > target_price
            hit_time = bars_held >= max_hold
            if hit_stop or hit_target or hit_time:
                exits.iloc[i] = True
                in_position = False
        else:
            if breakout_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_arr[i]
                a = atr_arr[i]
                stop_price = entry_price - stop_atr * a
                target_price = entry_price + target_atr * a
                bars_held = 0

    return entries, exits