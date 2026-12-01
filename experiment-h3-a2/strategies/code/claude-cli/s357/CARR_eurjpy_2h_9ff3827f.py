PARAM_SPACE = {
    "trend_len": (10, 60, "int"),
    "pullback_len": (3, 20, "int"),
    "atr_mult": (0.5, 3.0, "float"),
    "atr_len": (7, 28, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, trend_len, pullback_len, atr_mult, atr_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    rolling_high = close.rolling(pullback_len).max()
    rolling_low = close.rolling(pullback_len).min()

    pullback_from_high = rolling_high - close

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["pullback_from_high"] = pullback_from_high
    out["atr_threshold"] = atr_mult * atr
    out["atr_threshold_exit"] = atr_mult * atr * 1.5
    return out


def generate_signals(df, trend_len, pullback_len, atr_mult, atr_len, hold_bars):
    import numpy as np

    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, trend_len, pullback_len, atr_mult, atr_len, hold_bars)
    sma_trend = ind["sma_trend"]
    rolling_high = ind["rolling_high"]
    rolling_low = ind["rolling_low"]
    pullback_from_high = ind["pullback_from_high"]
    atr_threshold = ind["atr_threshold"]
    atr_threshold_exit = ind["atr_threshold_exit"]

    carry_structure_intact = close > sma_trend
    contained_pullback = (close < rolling_high) & (close > rolling_low)
    pullback_filter = pullback_from_high < atr_threshold
    resumption = close > open_

    entries = (
        carry_structure_intact
        & contained_pullback
        & pullback_filter
        & resumption
    ).fillna(False)

    structure_broken = close < sma_trend
    deleveraging = pullback_from_high > atr_threshold_exit

    early_exit = (structure_broken | deleveraging).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    entry_idx_positions = np.flatnonzero(entries.to_numpy())
    entries_arr = entries.to_numpy()
    early_exit_arr = early_exit.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if early_exit_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits


import pandas as pd