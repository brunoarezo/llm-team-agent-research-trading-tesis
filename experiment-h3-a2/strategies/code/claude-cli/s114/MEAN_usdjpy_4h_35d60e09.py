import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "dev_entry": (1.0, 4.0, "float"),
    "dev_exit": (-1.5, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, atr_n, dev_entry, dev_exit, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    sma = close.rolling(ma_n).mean()

    d = (close - sma) / atr
    trend_diff = sma - sma.shift(ma_n)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "d": d,
            "trend_diff": trend_diff,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, atr_n, dev_entry, dev_exit, hold_max):
    ind = indicators(df, ma_n, atr_n, dev_entry, dev_exit, hold_max)

    d = ind["d"]
    trend_up = ind["trend_diff"] > 0

    raw_entry = (d < -dev_entry) & trend_up
    raw_exit_signal = d > dev_exit
    valid = d.notna() & trend_up.notna()

    raw_entry_vals = raw_entry.to_numpy()
    raw_exit_vals = raw_exit_signal.to_numpy()
    valid_vals = valid.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        if in_position:
            bars_in_position += 1
            if raw_exit_vals[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits