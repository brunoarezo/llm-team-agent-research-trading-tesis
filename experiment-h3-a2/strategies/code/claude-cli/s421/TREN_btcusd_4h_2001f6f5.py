import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel": (15, 70, "int"),
    "trend_filter": (30, 220, "int"),
    "trail_pct": (2.0, 15.0, "float"),
}


def indicators(df, channel, trend_filter, trail_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(channel).max().shift(1)
    donchian_low_exit = low.rolling(max(int(channel / 2), 1)).min().shift(1)
    sma_trend = close.rolling(trend_filter).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_trend"] = sma_trend
    out["close"] = close
    return out


def generate_signals(df, channel, trend_filter, trail_pct):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, channel, trend_filter, trail_pct)
    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    sma_trend = ind["sma_trend"]

    breakout = close > donchian_high
    trend_ok = close > sma_trend
    raw_entry = breakout & trend_ok

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_close = -np.inf
    trail_factor = 1.0 - (trail_pct / 100.0)

    for i in range(n):
        if not in_position:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                peak_close = close.iloc[i]
        else:
            c = close.iloc[i]
            if c > peak_close:
                peak_close = c

            trail_stop_hit = c <= peak_close * trail_factor
            channel_exit_level = donchian_low_exit.iloc[i]
            channel_exit_hit = (
                not np.isnan(channel_exit_level) and close.iloc[i] < channel_exit_level
            )

            if trail_stop_hit or channel_exit_hit:
                exits.iloc[i] = True
                in_position = False
                peak_close = -np.inf

    return entries, exits