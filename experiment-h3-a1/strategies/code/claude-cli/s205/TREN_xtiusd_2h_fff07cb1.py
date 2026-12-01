import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "fast_n": (3, 15, "int"),
    "slow_n": (20, 80, "int"),
    "pos_thresh": (0.5, 0.9, "float"),
}


def indicators(df, don_n, fast_n, slow_n, pos_thresh):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    range_fast = tr.rolling(fast_n, min_periods=fast_n).mean()
    range_slow = tr.rolling(slow_n, min_periods=slow_n).mean()

    donchian_high_prev = high.rolling(don_n, min_periods=don_n).max().shift(1)
    donchian_low_prev = low.rolling(don_n, min_periods=don_n).min().shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["range_fast"] = range_fast
    out["range_slow"] = range_slow
    out["range_expansion"] = range_fast - range_slow
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_prev"] = donchian_low_prev
    out["close_position"] = close_position
    out["pos_thresh"] = pos_thresh
    return out


def generate_signals(df, don_n, fast_n, slow_n, pos_thresh):
    ind = indicators(df, don_n, fast_n, slow_n, pos_thresh)

    close = df["close"]

    new_high = close >= ind["donchian_high_prev"]
    range_expanding = ind["range_fast"] > ind["range_slow"]
    strong_close = ind["close_position"] >= pos_thresh

    entries = new_high & range_expanding & strong_close

    new_low = close < ind["donchian_low_prev"]
    range_contracting = ind["range_fast"] < ind["range_slow"]

    exits = new_low | range_contracting

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits