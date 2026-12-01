import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (40, 160, "int"),
    "pb_min": (0.2, 1.2, "float"),
    "pb_max": (1.5, 4.0, "float"),
    "atr_n": (7, 28, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, trend_n, pb_min, pb_max, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()
    sma_ref = sma_trend.shift(trend_n // 4)
    sma_rising = sma_trend > sma_ref

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    lookback = max(trend_n // 2, 1)
    rolling_high_close = close.rolling(lookback).max()

    pullback_atr = (rolling_high_close - close) / atr.replace(0, np.nan)

    regime_up = (close > sma_trend) & sma_rising
    shallow_pullback = (pullback_atr >= pb_min) & (pullback_atr <= pb_max)
    bullish_close = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_ref"] = sma_ref
    out["atr"] = atr
    out["rolling_high_close"] = rolling_high_close
    out["pullback_atr"] = pullback_atr
    out["regime_up"] = regime_up.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)
    out["bullish_close"] = bullish_close.astype(float)

    return out


def generate_signals(df, trend_n, pb_min, pb_max, atr_n, hold_max):
    close = df["close"]
    ind = indicators(df, trend_n, pb_min, pb_max, atr_n, hold_max)

    regime_up = ind["regime_up"].astype(bool)
    shallow_pullback = ind["shallow_pullback"].astype(bool)
    bullish_close = ind["bullish_close"].astype(bool)

    setup = regime_up & shallow_pullback & bullish_close

    entries = setup.shift(1).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    sma_trend = ind["sma_trend"]
    target_level = ind["rolling_high_close"]

    in_position = False
    entry_idx = -1
    entry_target = np.nan

    close_vals = close.values
    sma_vals = sma_trend.values
    target_vals = target_level.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_target = target_vals[i - 1] if i > 0 else np.nan
        else:
            bars_held = i - entry_idx
            regime_end = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            target_reached = (not np.isnan(entry_target)) and (close_vals[i] >= entry_target)
            time_stop = bars_held >= hold_max

            if regime_end or target_reached or time_stop:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1
                entry_target = np.nan

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits