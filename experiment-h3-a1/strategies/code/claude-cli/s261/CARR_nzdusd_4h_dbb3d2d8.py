import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "pullback_min": (0.2, 1.2, "float"),
    "pullback_max": (1.0, 3.0, "float"),
    "atr_n": (7, 25, "int"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, trend_n, pullback_min, pullback_max, atr_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    high_20 = high.rolling(20, min_periods=20).max().shift(1)

    pullback_atr = (high_20 - close) / atr.replace(0, np.nan)

    prev_bar_bullish = (close.shift(1) > open_.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["high_20_prev"] = high_20
    out["pullback_atr"] = pullback_atr
    out["prev_bar_bullish"] = prev_bar_bullish
    return out


def generate_signals(df, trend_n, pullback_min, pullback_max, atr_n, max_hold):
    close = df["close"]
    ind = indicators(df, trend_n, pullback_min, pullback_max, atr_n, max_hold)

    sma_trend = ind["sma_trend"]
    high_20_prev = ind["high_20_prev"]
    pullback_atr = ind["pullback_atr"]
    prev_bar_bullish = ind["prev_bar_bullish"] > 0.5

    trend_ok = close > sma_trend
    pullback_ok = (pullback_atr >= pullback_min) & (pullback_atr <= pullback_max)

    entry_signal = trend_ok & pullback_ok & prev_bar_bullish
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    sma_vals = sma_trend.values
    entry_sig_vals = entry_signal.values

    in_position = False
    bars_in_pos = 0
    target_high = np.nan

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
                target_high = high_20_prev.values[i]
        else:
            bars_in_pos += 1
            sma_now = sma_vals[i]
            close_now = close_vals[i]

            hit_target = (not np.isnan(target_high)) and (close_now >= target_high)
            lost_trend = (not np.isnan(sma_now)) and (close_now < sma_now)
            time_out = bars_in_pos >= max_hold

            if hit_target or lost_trend or time_out:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                target_high = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits