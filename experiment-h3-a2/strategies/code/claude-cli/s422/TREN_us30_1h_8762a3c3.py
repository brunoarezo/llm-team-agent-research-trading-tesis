import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (15, 70, "int"),
    "ma_slow": (90, 320, "int"),
    "persist_bars": (2, 10, "int"),
    "min_channel_pct": (0.005, 0.04, "float"),
    "trail_bars": (8, 35, "int"),
}


def indicators(df, ma_fast, ma_slow, persist_bars, min_channel_pct, trail_bars):
    close = df["close"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    above_slow = (close > sma_slow).astype(int)
    persist_count = above_slow.rolling(persist_bars).sum()

    donchian_high = df["high"].rolling(ma_slow).max()
    donchian_low = df["low"].rolling(ma_slow).min()
    channel_pct = (donchian_high - donchian_low) / close

    trail_stop = df["low"].rolling(trail_bars).min()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["persist_count"] = persist_count
    out["channel_pct"] = channel_pct
    out["trail_stop"] = trail_stop
    out["close"] = close
    return out


def generate_signals(df, ma_fast, ma_slow, persist_bars, min_channel_pct, trail_bars):
    ind = indicators(df, ma_fast, ma_slow, persist_bars, min_channel_pct, trail_bars)

    close = df["close"]

    fast_above_slow = ind["sma_fast"] > ind["sma_slow"]
    persistent = ind["persist_count"] >= persist_bars
    wide_channel = ind["channel_pct"] > min_channel_pct

    entries = fast_above_slow & persistent & wide_channel
    entries = entries.fillna(False)

    exit_fast = close < ind["sma_fast"]
    exit_trail = close < ind["trail_stop"].shift(1)

    exits = exit_fast | exit_trail
    exits = exits.fillna(False)

    return entries, exits