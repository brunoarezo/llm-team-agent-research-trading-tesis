import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_look": (2, 8, "int"),
    "n_trend": (20, 120, "int"),
    "hold_bars": (2, 12, "int"),
    "max_weekday": (1, 2, "int"),
}


def indicators(df, n_look, n_trend, hold_bars, max_weekday):
    close = df["close"]
    high = df["high"]

    ret_look = close - close.shift(n_look)
    sma_trend = close.rolling(n_trend).mean()
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    prior_high_max = high.shift(1).rolling(n_look - 1).max() if n_look > 1 else high.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ret_look"] = ret_look
    out["sma_trend"] = sma_trend
    out["weekday"] = weekday
    out["prior_high_max"] = prior_high_max
    out["close"] = close
    return out


def generate_signals(df, n_look, n_trend, hold_bars, max_weekday):
    ind = indicators(df, n_look, n_trend, hold_bars, max_weekday)

    close = df["close"]
    weekday_ok = ind["weekday"] <= max_weekday
    downmove = ind["ret_look"] < 0
    uptrend = close > ind["sma_trend"]

    entries_raw = weekday_ok & downmove & uptrend & ind["sma_trend"].notna() & ind["ret_look"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_idx = -1

    idx = df.index
    prior_high_max = ind["prior_high_max"]

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            early_exit = False
            if not pd.isna(prior_high_max.iloc[i]):
                early_exit = close.iloc[i] > prior_high_max.iloc[i]
            if bars_in_pos >= hold_bars or early_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_idx = -1
        else:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_idx = i

    if in_position:
        exits.iloc[-1] = True

    return entries, exits