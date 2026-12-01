import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (100, 300, "int"),
    "ma_fast": (10, 40, "int"),
    "ma_slow": (40, 120, "int"),
    "pos_thr": (0.55, 0.85, "float"),
    "max_hold": (50, 300, "int"),
}


def indicators(df, lookback, ma_fast, ma_slow, pos_thr, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    roll_max = high.rolling(lookback, min_periods=lookback).max()
    roll_min = low.rolling(lookback, min_periods=lookback).min()
    range_ = (roll_max - roll_min).replace(0, np.nan)

    pos = (close - roll_min) / range_

    fast = close.rolling(ma_fast, min_periods=ma_fast).mean()
    slow = close.rolling(ma_slow, min_periods=ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["pos"] = pos
    out["ma_fast"] = fast
    out["ma_slow"] = slow
    out["ma_diff"] = fast - slow
    out["close_up"] = close > close.shift(1)
    return out


def generate_signals(df, lookback, ma_fast, ma_slow, pos_thr, max_hold):
    close = df["close"]
    ind = indicators(df, lookback, ma_fast, ma_slow, pos_thr, max_hold)

    pos = ind["pos"]
    fast = ind["ma_fast"]
    slow = ind["ma_slow"]

    bullish_regime = pos > pos_thr
    trend_up = fast > slow
    continuation = close > close.shift(1)

    entries_raw = bullish_regime & trend_up & continuation

    valid = pos.notna() & fast.notna() & slow.notna()
    entries = entries_raw & valid
    entries = entries.fillna(False)

    exit_below_fast = close < fast
    exit_regime_off = pos < 0.5

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_below_fast_arr = exit_below_fast.fillna(False).to_numpy()
    exit_regime_off_arr = exit_regime_off.fillna(False).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_below_fast_arr[i] or exit_regime_off_arr[i] or bars_in_trade >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits