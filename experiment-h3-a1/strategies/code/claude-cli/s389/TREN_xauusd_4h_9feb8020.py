import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_win": (5, 30, "int"),
    "slow_win": (20, 80, "int"),
    "slope_lag": (3, 15, "int"),
    "trail_win": (3, 20, "int"),
}

def indicators(df, fast_win, slow_win, slope_lag, trail_win):
    close = df["close"]

    ma_fast = close.rolling(fast_win).mean()
    ma_slow = close.rolling(slow_win).mean()
    ma_slow_lag = ma_slow.shift(slope_lag)
    ma_slow_slope = ma_slow - ma_slow_lag

    trail_min = close.shift(1).rolling(trail_win).min()

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["ma_slow_lag"] = ma_slow_lag
    out["ma_slow_slope"] = ma_slow_slope
    out["trail_min"] = trail_min
    return out

def generate_signals(df, fast_win, slow_win, slope_lag, trail_win):
    close = df["close"]
    ind = indicators(df, fast_win, slow_win, slope_lag, trail_win)

    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    ma_slow_slope = ind["ma_slow_slope"]
    trail_min = ind["trail_min"]

    long_condition = (
        (close > ma_fast)
        & (close > ma_slow)
        & (ma_slow_slope > 0)
    )

    exit_condition = (close < trail_min) | (close < ma_slow)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    for i in range(len(df)):
        if not in_position:
            if bool(long_condition.iloc[i]):
                entries.iloc[i] = True
                in_position = True
        else:
            if bool(exit_condition.iloc[i]):
                exits.iloc[i] = True
                in_position = False

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits