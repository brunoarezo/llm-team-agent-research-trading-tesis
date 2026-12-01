import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (30, 150, "int"),
    "slope_lb": (5, 40, "int"),
    "dip_atr": (0.3, 2.5, "float"),
    "atr_len": (7, 28, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_slow, slope_lb, dip_atr, atr_len, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_slow = close.rolling(ma_slow).mean()
    sma_slow_ref = sma_slow.shift(slope_lb)
    slope = sma_slow - sma_slow_ref

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    dist = sma_slow - close
    dist_in_atr = dist / atr

    out = pd.DataFrame(
        {
            "sma_slow": sma_slow,
            "slope": slope,
            "atr": atr,
            "dist_in_atr": dist_in_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_slow, slope_lb, dip_atr, atr_len, hold_max):
    ind = indicators(df, ma_slow, slope_lb, dip_atr, atr_len, hold_max)
    close = df["close"]

    trend_up = ind["slope"] > 0
    deep_dip = ind["dist_in_atr"] > dip_atr

    valid = ind["sma_slow"].notna() & ind["slope"].notna() & ind["atr"].notna()

    entries_raw = trend_up & deep_dip & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    close_vals = close.values
    sma_vals = ind["sma_slow"].values
    entry_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entry_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            back_above = (
                not np.isnan(sma_vals[i]) and close_vals[i] > sma_vals[i]
            )
            timed_out = bars_since_entry >= hold_max
            if back_above or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0

    return entries, exits