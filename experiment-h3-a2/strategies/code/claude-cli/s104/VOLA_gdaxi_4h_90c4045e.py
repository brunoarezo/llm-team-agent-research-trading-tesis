import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 120, "int"),
    "pull_n": (5, 40, "int"),
    "atr_n": (5, 30, "int"),
    "atr_ratio": (0.4, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, trend_n, pull_n, atr_n, atr_ratio, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    sma_trend = close.rolling(trend_n).mean()
    sma_pull = close.rolling(pull_n).mean()
    atr_short = true_range.rolling(atr_n).mean()
    atr_long = true_range.rolling(atr_n * 4).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["sma_trend"] = sma_trend
    out["sma_pull"] = sma_pull
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["atr_long_threshold"] = atr_long * atr_ratio
    return out


def generate_signals(df, trend_n, pull_n, atr_n, atr_ratio, max_hold):
    ind = indicators(df, trend_n, pull_n, atr_n, atr_ratio, max_hold)

    close = df["close"]
    trend_ok = close > ind["sma_trend"]
    pullback_ok = close < ind["sma_pull"]
    vol_contraction = ind["atr_short"] < ind["atr_long_threshold"]
    pullback_resolved = close >= ind["sma_pull"]

    raw_entry = (trend_ok & pullback_ok & vol_contraction).fillna(False)
    resolved = pullback_resolved.fillna(False)

    raw_entry_list = raw_entry.tolist()
    resolved_list = resolved.tolist()

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry_list[i]:
                entries_list[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if resolved_list[i] or bars_in_trade >= max_hold:
                exits_list[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)

    return entries, exits