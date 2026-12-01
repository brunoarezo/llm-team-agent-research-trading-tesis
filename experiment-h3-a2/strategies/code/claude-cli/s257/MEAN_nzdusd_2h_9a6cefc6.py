import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "lookback": (40, 250, "int"),
    "pctl_low": (2.0, 25.0, "float"),
    "ma_exit": (5, 40, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, lookback, pctl_low, ma_exit, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    r = (close - prev_close) / atr.replace(0, np.nan)

    threshold = r.rolling(lookback, min_periods=lookback).quantile(pctl_low / 100.0)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    ma = close.rolling(ma_exit, min_periods=ma_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["r"] = r
    out["threshold"] = threshold
    out["close_pos"] = close_pos
    out["ma_exit"] = ma
    return out


def generate_signals(df, atr_n, lookback, pctl_low, ma_exit, hold_max):
    ind = indicators(df, atr_n, lookback, pctl_low, ma_exit, hold_max)

    r = ind["r"]
    threshold = ind["threshold"]
    close_pos = ind["close_pos"]
    ma = ind["ma_exit"]
    close = df["close"]

    raw_entry = (r <= threshold) & (close_pos < 0.34)
    raw_entry = raw_entry.fillna(False)

    valid = r.notna() & threshold.notna() & close_pos.notna()
    entry_signal = raw_entry & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ma.values
    entry_vals = entry_signal.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            cross_up = (not np.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            timed_out = bars_in_trade >= hold_max
            if cross_up or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits