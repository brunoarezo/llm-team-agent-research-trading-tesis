import numpy as np
import pandas as pd

PARAM_SPACE = {
    "g": (0.001, 0.02, "float"),
    "R": (0.5, 3.0, "float"),
    "N": (5, 30, "int"),
    "H": (2, 20, "int"),
}


def indicators(df, g, R, N, H):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    day = pd.Series(df.index.normalize(), index=df.index)
    is_new_day = day.ne(day.shift(1))

    prev_close = close.shift(1)

    gap = open_ / prev_close - 1.0

    prev_close_prev_bar = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_prev_bar).abs(),
            (low - prev_close_prev_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=N, min_periods=N).mean()
    atr_ref = atr.shift(1)

    bar_range = high - low

    session_anchor = prev_close.where(is_new_day)
    session_close_ref = session_anchor.ffill()

    bars_since_day_start = day.groupby(day).cumcount()
    bars_since_day_start = pd.Series(bars_since_day_start.values, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["is_new_day"] = is_new_day
    out["gap"] = gap
    out["atr_ref"] = atr_ref
    out["bar_range"] = bar_range
    out["range_over_atr"] = bar_range / atr_ref
    out["session_close_ref"] = session_close_ref
    out["bars_since_day_start"] = bars_since_day_start
    return out


def generate_signals(df, g, R, N, H):
    ind = indicators(df, g, R, N, H)
    close = df["close"]

    entries = (
        ind["is_new_day"]
        & (ind["gap"] < -g)
        & (ind["bar_range"] <= R * ind["atr_ref"])
    )
    entries = entries.fillna(False)

    gap_closed = close >= ind["session_close_ref"]
    time_stop = ind["bars_since_day_start"] >= H

    exits = (gap_closed | time_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits