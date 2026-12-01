import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (20, 80, "int"),
    "lookback_high": (5, 40, "int"),
    "pullback_atr": (0.2, 2.0, "float"),
    "atr_period": (7, 28, "int"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, ma_slow, lookback_high, pullback_atr, atr_period, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_slow).mean()
    ma_prev = ma.shift(ma_slow)
    trend_up = ma > ma_prev

    rolling_high = close.rolling(lookback_high).max()
    rolling_high_prev = rolling_high.shift(1)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    distance_atr = (rolling_high_prev - close) / atr

    out = pd.DataFrame(index=df.index)
    out["ma_slow"] = ma
    out["ma_slow_prev"] = ma_prev
    out["trend_up"] = trend_up.astype(float)
    out["rolling_high_prev"] = rolling_high_prev
    out["atr"] = atr
    out["distance_atr"] = distance_atr
    out["close_up"] = (close > prev_close).astype(float)

    return out


def generate_signals(df, ma_slow, lookback_high, pullback_atr, atr_period, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_slow).mean()
    ma_prev = ma.shift(ma_slow)
    trend_up = ma > ma_prev

    rolling_high_prev = close.rolling(lookback_high).max().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    pullback_ok = (rolling_high_prev - close) > (pullback_atr * atr)
    close_up = close > prev_close

    entries = trend_up & pullback_ok & close_up
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_high = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    rh_arr = rolling_high_prev.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(target_high)) and (close_arr[i] > target_high)
            broke_trend = (not np.isnan(ma_arr[i])) and (close_arr[i] < ma_arr[i])
            timed_out = bars_held >= hold_bars
            if hit_target or broke_trend or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_high = np.nan
        else:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                target_high = rh_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits