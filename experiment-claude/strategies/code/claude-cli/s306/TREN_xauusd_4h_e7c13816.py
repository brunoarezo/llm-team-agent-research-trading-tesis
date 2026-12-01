import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_period": (10, 35, "int"),
    "slow_period": (50, 110, "int"),
    "atr_period": (7, 25, "int"),
    "compression_pct": (25.0, 55.0, "float"),
    "channel_period": (5, 20, "int"),
}


def indicators(df, fast_period, slow_period, atr_period, compression_pct, channel_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_fast = close.ewm(span=fast_period, adjust=False).mean()
    ema_slow = close.ewm(span=slow_period, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()
    atr_rel = atr / close

    lookback = 200
    min_p = max(20, lookback // 4)
    atr_rel_percentile = atr_rel.rolling(lookback, min_periods=min_p).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    channel_high = high.rolling(channel_period).max()
    channel_low = low.rolling(channel_period).min()

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["atr"] = atr
    out["atr_rel"] = atr_rel
    out["atr_rel_percentile"] = atr_rel_percentile
    out["channel_high"] = channel_high
    out["channel_low"] = channel_low
    return out


def generate_signals(df, fast_period, slow_period, atr_period, compression_pct, channel_period):
    ind = indicators(
        df,
        fast_period=fast_period,
        slow_period=slow_period,
        atr_period=atr_period,
        compression_pct=compression_pct,
        channel_period=channel_period,
    )

    close = df["close"]

    ema_fast_prev = ind["ema_fast"].shift(1)
    ema_slow_prev = ind["ema_slow"].shift(1)
    trend_up_prev = ema_fast_prev > ema_slow_prev

    cross_recent = trend_up_prev.copy()
    for shift_n in range(1, 4):
        cross_recent = cross_recent | (
            trend_up_prev & (~(ema_fast_prev.shift(shift_n) > ema_slow_prev.shift(shift_n)))
        )

    compression_prev = ind["atr_rel_percentile"].shift(1) < compression_pct

    prior_high = ind["channel_high"].shift(1).shift(1)
    close_prev = close.shift(1)
    breakout_prev = close_prev > prior_high

    entries = trend_up_prev & compression_prev & breakout_prev
    entries = entries.fillna(False)

    trend_down_now = ind["ema_fast"] < ind["ema_slow"]

    channel_low_prev = ind["channel_low"].shift(1)
    channel_stop = close < channel_low_prev

    exits = (trend_down_now | channel_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits