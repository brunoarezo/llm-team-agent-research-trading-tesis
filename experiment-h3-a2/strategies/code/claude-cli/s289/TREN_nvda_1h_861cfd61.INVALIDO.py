import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_rapida": (5, 30, "int"),
    "ema_lenta": (20, 80, "int"),
    "lookback_touch": (2, 10, "int"),
    "breakout_n": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ema_rapida, ema_lenta, lookback_touch, breakout_n, hold_max):
    ema_fast = df["close"].ewm(span=ema_rapida, adjust=False).mean()
    ema_slow = df["close"].ewm(span=ema_lenta, adjust=False).mean()

    below_fast = df["low"] < ema_fast
    touched_recently = below_fast.rolling(window=lookback_touch, min_periods=1).max().astype(bool)

    close_below_prev = df["close"].shift(1) < ema_fast.shift(1)
    reentry = (df["close"] > ema_fast) & close_below_prev

    rolling_max_prior = df["high"].shift(1).rolling(window=breakout_n, min_periods=1).max()

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["touched_recently"] = touched_recently
    out["reentry"] = reentry
    out["rolling_max_prior"] = rolling_max_prior
    return out


def generate_signals(df, ema_rapida, ema_lenta, lookback_touch, breakout_n, hold_max):
    ind = indicators(df, ema_rapida, ema_lenta, lookback_touch, breakout_n, hold_max)

    uptrend = ind["ema_fast"] > ind["ema_slow"]

    entries = uptrend & ind["touched_recently"] & ind["reentry"]
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_target = np.nan

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                entry_target = ind["rolling_max_prior"].iloc[i]
        else:
            close_i = df["close"].iloc[i]
            ema_slow_i = ind["ema_slow"].iloc[i]
            bars_held = i - entry_idx

            trend_broken = close_i < ema_slow_i
            target_hit = (not np.isnan(entry_target)) and (close_i > entry_target)
            time_out = bars_held >= hold_max

            if trend_broken or target_hit or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_target = np.nan

    return entries, exits