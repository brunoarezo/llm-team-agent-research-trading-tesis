import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ret_min": (0.3, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
    "stop_atr": (0.2, 3.0, "float"),
}


def indicators(df, atr_n, ret_min, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    close1 = close.shift(1)
    close2 = close.shift(2)
    tr1 = tr.shift(1)
    tr2 = tr.shift(2)
    high1 = high.shift(1)
    high2 = high.shift(2)
    low1 = low.shift(1)
    low2 = low.shift(2)

    seq_high = pd.concat([high, high1, high2], axis=1).max(axis=1)
    seq_low = pd.concat([low, low1, low2], axis=1).min(axis=1)

    ret3 = close - close2
    ret3_atr = ret3 / atr

    desc_closes = (close < close1) & (close1 < close2)
    range_decreasing = (tr < tr1) & (tr1 < tr2)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["ret3_atr"] = ret3_atr
    out["seq_high"] = seq_high
    out["seq_low"] = seq_low
    out["desc_closes"] = desc_closes.astype(float)
    out["range_decreasing"] = range_decreasing.astype(float)
    return out


def generate_signals(df, atr_n, ret_min, hold_bars, stop_atr):
    ind = indicators(df, atr_n, ret_min, hold_bars, stop_atr)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    setup = (
        (ind["desc_closes"] > 0)
        & (ind["range_decreasing"] > 0)
        & (ind["ret3_atr"] < -ret_min)
        & ind["atr"].notna()
    )

    setup_arr = setup.values
    close_arr = close.values
    seq_high_arr = ind["seq_high"].values
    seq_low_arr = ind["seq_low"].values
    atr_arr = ind["atr"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    target = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            if close_arr[i] >= target or close_arr[i] <= stop_level or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
            continue

        if setup_arr[i]:
            entries_arr[i] = True
            in_position = True
            entry_i = i
            target = seq_high_arr[i]
            stop_level = seq_low_arr[i] - stop_atr * atr_arr[i]

    entries[:] = entries_arr
    exits[:] = exits_arr
    return entries, exits