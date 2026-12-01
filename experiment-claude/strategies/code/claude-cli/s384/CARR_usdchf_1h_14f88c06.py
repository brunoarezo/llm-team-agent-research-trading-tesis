import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (40, 120, "int"),
    "ma_fast": (5, 20, "int"),
    "pullback_lookback": (2, 10, "int"),
    "pullback_atr_max": (0.5, 3.0, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, ma_slow, ma_fast, pullback_lookback, pullback_atr_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(ma_slow).mean()
    sma_slow_ref = sma_slow.shift(ma_slow // 2)
    ema_fast = close.ewm(span=ma_fast, adjust=False).mean()

    prev_range = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = prev_range.rolling(14).mean()

    rolling_high = high.rolling(pullback_lookback).max()
    pullback_depth = (rolling_high - close) / atr14

    trend_up = (close > sma_slow) & (sma_slow > sma_slow_ref)
    bar_bearish = close < df["open"]
    below_fast_above_slow = (close < ema_fast) & (close > sma_slow)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_slow_ref"] = sma_slow_ref
    out["ema_fast"] = ema_fast
    out["atr14"] = atr14
    out["pullback_depth"] = pullback_depth
    out["trend_up"] = trend_up.astype(float)
    out["bar_bearish"] = bar_bearish.astype(float)
    out["below_fast_above_slow"] = below_fast_above_slow.astype(float)
    return out


def generate_signals(df, ma_slow, ma_fast, pullback_lookback, pullback_atr_max, hold_max):
    close = df["close"]
    ind = indicators(df, ma_slow, ma_fast, pullback_lookback, pullback_atr_max, hold_max)

    trend_up = ind["trend_up"].astype(bool)
    bar_bearish = ind["bar_bearish"].astype(bool)
    below_fast_above_slow = ind["below_fast_above_slow"].astype(bool)
    pullback_ok = ind["pullback_depth"] < pullback_atr_max

    raw_setup = trend_up & bar_bearish & below_fast_above_slow & pullback_ok
    setup = raw_setup.shift(1).fillna(False)

    sma_slow_prev = ind["sma_slow"].shift(1)
    ema_fast_prev = ind["ema_fast"].shift(1)

    entries = setup & (~setup.shift(1).fillna(False))

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = close.iloc[i] > ema_fast_prev.iloc[i] if not np.isnan(ema_fast_prev.iloc[i]) else False
            protective = close.iloc[i] < sma_slow_prev.iloc[i] if not np.isnan(sma_slow_prev.iloc[i]) else False
            timed_out = bars_held >= hold_max
            if recovered or protective or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if entries.iloc[i] and not in_position:
            in_position = True
            bars_held = 0

    entries = entries & ~exits

    return entries, exits