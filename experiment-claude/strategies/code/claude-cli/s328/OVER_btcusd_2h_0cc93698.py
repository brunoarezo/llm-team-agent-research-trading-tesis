import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (14, 22, "int"),
    "weak_n": (2, 6, "int"),
    "sma_n": (10, 40, "int"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, entry_hour, weak_n, sma_n, hold_bars):
    close = df["close"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    weak_return = close.pct_change(weak_n)

    bar_hour = df.index.hour
    is_entry_hour = pd.Series(bar_hour == entry_hour, index=df.index)

    below_sma = close < sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["weak_return"] = weak_return
    out["is_entry_hour"] = is_entry_hour
    out["below_sma"] = below_sma

    return out


def generate_signals(df, entry_hour, weak_n, sma_n, hold_bars):
    ind = indicators(df, entry_hour, weak_n, sma_n, hold_bars)

    entries = (
        ind["is_entry_hour"]
        & (ind["weak_return"] < 0)
        & ind["below_sma"]
    ).fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_arr = np.zeros(len(df), dtype=bool)

    n = len(df)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exit_arr[exit_pos] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits