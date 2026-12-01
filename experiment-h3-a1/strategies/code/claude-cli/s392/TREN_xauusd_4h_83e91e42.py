import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 40, "int"),
    "ma_slow": (45, 220, "int"),
    "atr_len": (7, 40, "int"),
    "range_mult": (0.4, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_fast, ma_slow, atr_len, range_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_range = prev_high - prev_low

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
    atr_prev = atr.shift(1)

    range_threshold = range_mult * atr_prev

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["prev_range"] = prev_range
    out["atr_prev"] = atr_prev
    out["range_threshold"] = range_threshold
    out["trend_aligned"] = (close > sma_slow) & (sma_fast > sma_slow)
    out["calm_bar"] = prev_range < range_threshold
    out["momentum_up"] = close > close.shift(1)
    return out


def generate_signals(df, ma_fast, ma_slow, atr_len, range_mult, hold_max):
    ind = indicators(df, ma_fast, ma_slow, atr_len, range_mult, hold_max)

    entries = (
        ind["trend_aligned"].fillna(False)
        & ind["calm_bar"].fillna(False)
        & ind["momentum_up"].fillna(False)
    )

    exit_fast_cross = (df["close"] < ind["sma_fast"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    exit_cross_arr = exit_fast_cross.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_cross_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if (not in_position) and entries_arr[i] and not exits_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits