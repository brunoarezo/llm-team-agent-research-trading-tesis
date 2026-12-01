import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fast_len": (30, 100, "int"),
    "slow_len": (150, 350, "int"),
    "vol_len": (30, 100, "int"),
    "tp_mult": (0.5, 2.0, "float"),
    "hold_max": (30, 100, "int"),
}


def indicators(df, fast_len, slow_len, vol_len, tp_mult, hold_max):
    close = df["close"]

    ema_fast = close.ewm(span=fast_len, adjust=False, min_periods=fast_len).mean()
    ema_slow = close.ewm(span=slow_len, adjust=False, min_periods=slow_len).mean()

    returns = close.pct_change()
    vol = returns.rolling(vol_len, min_periods=vol_len).std()

    tp_level = ema_fast + tp_mult * vol * close

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["vol"] = vol
    out["tp_level"] = tp_level
    out["uptrend"] = (ema_fast > ema_slow).astype(float)
    out["pullback"] = ((close < ema_fast) & (close > ema_slow)).astype(float)

    return out


def generate_signals(df, fast_len, slow_len, vol_len, tp_mult, hold_max):
    close = df["close"]
    ind = indicators(df, fast_len, slow_len, vol_len, tp_mult, hold_max)

    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    tp_level = ind["tp_level"]

    uptrend = ema_fast > ema_slow
    pullback = (close < ema_fast) & (close > ema_slow)

    condition = uptrend & pullback
    condition_prev = condition.shift(1).fillna(False)

    entries = condition & (~condition_prev)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ema_fast_arr = ema_fast.to_numpy()
    ema_slow_arr = ema_slow.to_numpy()
    tp_arr = tp_level.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1

            valid_tp = not math.isnan(tp_arr[i])
            take_profit = valid_tp and (close_arr[i] > tp_arr[i])

            valid_ema = not (math.isnan(ema_fast_arr[i]) or math.isnan(ema_slow_arr[i]))
            trend_break = valid_ema and (ema_fast_arr[i] < ema_slow_arr[i])

            time_stop = bars_held >= hold_max

            if take_profit or trend_break or time_stop:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits