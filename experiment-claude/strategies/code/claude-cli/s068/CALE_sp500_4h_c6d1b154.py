import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 120, "int"),
    "hold_bars": (2, 20, "int"),
}

def indicators(df, trend_n, hold_bars):
    close = df["close"]
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["dayofweek"] = df.index.dayofweek.astype(float)
    return out


def generate_signals(df, trend_n, hold_bars):
    close = df["close"]
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_day = dow.isin([0, 1])

    day_id = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = day_id != day_id.shift(1)

    prev_close = close.shift(1)
    prev_sma = sma_trend.shift(1)
    regime_ok = prev_close >= prev_sma

    raw_entry = is_target_day & is_first_bar_of_day & regime_ok
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
            continue

        if raw_entry.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            bars_since_entry = 0

    return entries, exits