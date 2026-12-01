import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (10, 60, "int"),
    "rank_n": (60, 250, "int"),
    "comp_pct": (0.10, 0.50, "float"),
    "trend_n": (20, 150, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, range_n, rank_n, comp_pct, trend_n, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    channel_high = high.rolling(range_n).max()
    channel_low = low.rolling(range_n).min()
    channel_range = (channel_high - channel_low) / close

    rank_min_periods = max(2, rank_n // 4)
    comp_threshold = channel_range.rolling(rank_n, min_periods=rank_min_periods).quantile(comp_pct)

    is_compressed = channel_range < comp_threshold

    breakout_level = high.shift(1).rolling(range_n).max()
    trend_ma = close.rolling(trend_n).mean()
    exit_level = low.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["channel_range"] = channel_range
    out["comp_threshold"] = comp_threshold
    out["is_compressed"] = is_compressed
    out["breakout_level"] = breakout_level
    out["trend_ma"] = trend_ma
    out["exit_level"] = exit_level
    return out


def generate_signals(df, range_n, rank_n, comp_pct, trend_n, exit_n):
    ind = indicators(df, range_n, rank_n, comp_pct, trend_n, exit_n)
    close = df["close"]

    entries = (
        ind["is_compressed"].shift(1).fillna(False)
        & (close > ind["breakout_level"])
        & (close > ind["trend_ma"])
    )

    exits = close < ind["exit_level"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits