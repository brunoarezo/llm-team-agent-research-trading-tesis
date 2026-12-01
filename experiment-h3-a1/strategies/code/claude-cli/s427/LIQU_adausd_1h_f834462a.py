import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_hours": (4, 36, "int"),
    "drop_atr": (1.0, 3.5, "float"),
    "hold_bars": (4, 36, "int"),
    "atr_window": (12, 72, "int"),
}


def indicators(df, lookback_hours, drop_atr, hold_bars, atr_window):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()

    ret_lookback = close - close.shift(lookback_hours)
    threshold = -drop_atr * atr

    is_weekend = df.index.dayofweek.isin([5, 6])

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_lookback"] = ret_lookback
    out["threshold"] = threshold
    out["is_weekend"] = is_weekend
    out["prior_close"] = close.shift(lookback_hours)
    return out


def generate_signals(df, lookback_hours, drop_atr, hold_bars, atr_window):
    ind = indicators(df, lookback_hours, drop_atr, hold_bars, atr_window)
    close = df["close"]

    raw_entry_condition = (
        ind["is_weekend"]
        & (ind["ret_lookback"] < ind["threshold"])
        & ind["atr"].notna()
        & ind["ret_lookback"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    prior_close_at_entry = np.nan

    close_vals = close.values
    prior_close_vals = ind["prior_close"].values
    raw_entry_vals = raw_entry_condition.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                prior_close_at_entry = prior_close_vals[i]
        else:
            bars_held = i - entry_idx
            recovered = (
                not math.isnan(prior_close_at_entry)
                and close_vals[i] >= prior_close_at_entry
            )
            if bars_held >= hold_bars or recovered:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                prior_close_at_entry = np.nan

    return entries, exits