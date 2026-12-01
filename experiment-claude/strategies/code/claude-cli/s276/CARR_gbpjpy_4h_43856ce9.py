import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (50, 250, "int"),
    "ma_persist": (5, 60, "int"),
    "pullback_n": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_largo, ma_persist, pullback_n, hold_max):
    close = df["close"]
    open_ = df["open"]

    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    above_anchor = (close > sma_largo).astype(int)
    persist_count = above_anchor.groupby(
        (above_anchor != above_anchor.shift()).cumsum()
    ).cumsum()
    persist_count = persist_count.where(above_anchor == 1, 0)

    prev_close = close.shift(1)
    prev_open = open_.shift(1)
    prev_bar_down = prev_close < prev_open

    rolling_high = close.shift(1).rolling(window=pullback_n, min_periods=pullback_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["persist_count"] = persist_count
    out["prev_bar_down"] = prev_bar_down.astype(float)
    out["rolling_high_pullback"] = rolling_high
    out["close"] = close
    return out


def generate_signals(df, ma_largo, ma_persist, pullback_n, hold_max):
    close = df["close"]
    open_ = df["open"]

    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    above_anchor = (close > sma_largo).astype(int)
    persist_count = above_anchor.groupby(
        (above_anchor != above_anchor.shift()).cumsum()
    ).cumsum()
    persist_count = persist_count.where(above_anchor == 1, 0)

    anchor_respected = persist_count >= ma_persist

    prev_close = close.shift(1)
    prev_open = open_.shift(1)
    prev_bar_down = prev_close < prev_open

    rolling_high = close.shift(1).rolling(window=pullback_n, min_periods=pullback_n).max()
    not_at_extreme = close < rolling_high

    entries_raw = anchor_respected & prev_bar_down & not_at_extreme
    entries_raw = entries_raw.fillna(False)

    valid = sma_largo.notna() & rolling_high.notna()
    entries = entries_raw & valid

    lost_anchor = (close < sma_largo).fillna(False)

    entries_arr = entries.to_numpy()
    lost_anchor_arr = lost_anchor.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if lost_anchor_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits