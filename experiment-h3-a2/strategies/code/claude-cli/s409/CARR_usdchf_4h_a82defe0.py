import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 80, "int"),
    "vol_ratio": (0.5, 1.2, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_len, vol_ratio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_short = close.rolling(ma_len).mean()
    ma_long = close.rolling(4 * ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_fast = tr.rolling(5).mean()
    atr_slow = tr.rolling(50).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_short"] = ma_short
    out["ma_long"] = ma_long
    out["atr_fast"] = atr_fast
    out["atr_slow"] = atr_slow
    out["atr_ratio"] = atr_fast / atr_slow
    out["trend_up"] = (ma_short > ma_long).astype(int)
    out["pullback"] = ((close < ma_short) & (close > ma_long)).astype(int)
    out["ordered_pullback"] = (out["atr_ratio"] < vol_ratio).astype(int)
    return out


def generate_signals(df, ma_len, vol_ratio, hold_max):
    close = df["close"]
    ind = indicators(df, ma_len, vol_ratio, hold_max)

    ma_short = ind["ma_short"]
    ma_long = ind["ma_long"]
    atr_ratio = ind["atr_ratio"]

    valid = ma_short.notna() & ma_long.notna() & atr_ratio.notna()

    entry_cond = (
        (ma_short > ma_long)
        & (close < ma_short)
        & (close > ma_long)
        & (atr_ratio < vol_ratio)
        & valid
    )

    exit_signal_cond = ((close > ma_short) | (close < ma_long)) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_arr = entry_cond.to_numpy()
    exit_arr = exit_signal_cond.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits