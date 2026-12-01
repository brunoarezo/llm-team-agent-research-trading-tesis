import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (30, 150, "int"),
    "hold_bars": (1, 5, "int"),
    "hold_max": (2, 10, "int"),
    "session_bars": (5, 9, "int"),
}


def indicators(df, sma_largo, hold_bars, hold_max, session_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_largo, min_periods=sma_largo).mean()
    midpoint = (high + low) / 2.0
    bar_return = close.pct_change()

    bar_idx_in_session = np.arange(len(df)) % session_bars
    is_last_bar = pd.Series(bar_idx_in_session == (session_bars - 1), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma
    out["midpoint"] = midpoint
    out["bar_return"] = bar_return
    out["is_last_bar_session"] = is_last_bar
    out["close_below_mid"] = close < midpoint
    out["above_regime_sma"] = close > sma
    return out


def generate_signals(df, sma_largo, hold_bars, hold_max, session_bars):
    ind = indicators(df, sma_largo, hold_bars, hold_max, session_bars)

    n = len(df)
    close_below_mid = ind["close_below_mid"].fillna(False)
    neg_return = (ind["bar_return"] < 0).fillna(False)
    above_sma = ind["above_regime_sma"].fillna(False)
    is_last_bar = ind["is_last_bar_session"].fillna(False)

    trigger = (is_last_bar & close_below_mid & neg_return & above_sma).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if bars_held >= hold_bars or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
                entry_i = -1
        else:
            if i > 0 and trigger[i - 1]:
                entries[i] = True
                in_position = True
                bars_held = 0
                entry_i = i

    if in_position and n > 0:
        exits[n - 1] = True

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits