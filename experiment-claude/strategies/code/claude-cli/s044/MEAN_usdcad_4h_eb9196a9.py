import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 100, "int"),
    "k": (1.0, 3.5, "float"),
    "atr_n": (5, 20, "int"),
    "hold_max": (6, 36, "int"),
}


def indicators(df, ma_n, k, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    sd = close.rolling(ma_n, min_periods=ma_n).std()
    lower_band = ma - k * sd

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_ref = atr.rolling(4 * atr_n, min_periods=4 * atr_n).mean()

    dist_to_ma = close - ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["dist_to_ma"] = dist_to_ma
    return out


def generate_signals(df, ma_n, k, atr_n, hold_max):
    ind = indicators(df, ma_n, k, atr_n, hold_max)
    close = df["close"]

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    atr = ind["atr"]
    atr_ref = ind["atr_ref"]

    valid = ma.notna() & lower_band.notna() & atr.notna() & atr_ref.notna()

    contained_range = atr <= atr_ref
    dislocated = close < lower_band

    raw_entry = valid & dislocated & contained_range

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            reached_ma = (not np.isnan(ma_vals[i])) and close_vals[i] >= ma_vals[i]
            timed_out = bars_in_trade >= hold_max
            if reached_ma or timed_out:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits