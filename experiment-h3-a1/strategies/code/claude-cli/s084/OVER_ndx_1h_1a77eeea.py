import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 120, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, trend_n, hold_bars):
    sma_trend = df["close"].rolling(trend_n).mean()
    above_trend = df["close"] - sma_trend

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["above_trend"] = above_trend
    return out


def generate_signals(df, trend_n, hold_bars):
    ind = indicators(df, trend_n, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx = df.index
    hours = idx.hour

    is_close_bar = hours == 15

    trend_ok = ind["above_trend"] > 0

    raw_entry = is_close_bar & trend_ok

    entry_positions = np.where(raw_entry.to_numpy())[0]

    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            entries.iloc[pos] = True
            exits.iloc[exit_pos] = True

    return entries, exits