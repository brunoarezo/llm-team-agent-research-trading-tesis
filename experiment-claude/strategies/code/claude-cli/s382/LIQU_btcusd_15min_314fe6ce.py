import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "k_range": (1.0, 3.0, "float"),
    "wick_frac": (0.3, 0.8, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_len, k_range, wick_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    rango = high - low

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_prev = tr.rolling(window=atr_len, min_periods=atr_len).mean().shift(1)

    lower_wick = np.minimum(open_, close) - low
    lower_wick_frac = lower_wick / rango.replace(0, np.nan)

    close_pos = (close - low) / rango.replace(0, np.nan)

    range_ratio = rango / atr_prev.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr_prev"] = atr_prev
    out["range_ratio"] = range_ratio
    out["lower_wick_frac"] = lower_wick_frac
    out["close_pos"] = close_pos

    return out


def generate_signals(df, atr_len, k_range, wick_frac, hold_bars):
    ind = indicators(df, atr_len, k_range, wick_frac, hold_bars)

    cond_range = ind["range_ratio"] > k_range
    cond_wick = ind["lower_wick_frac"] >= wick_frac
    cond_close = ind["close_pos"] > 0.66

    signal_bar = cond_range & cond_wick & cond_close
    signal_bar = signal_bar.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    signal = signal_bar.values

    in_position = False
    entry_idx = None
    sig_high = None
    sig_low = None

    for i in range(n):
        if not in_position:
            if signal[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                sig_high = high[i]
                sig_low = low[i]
        else:
            bars_held = i - entry_idx
            exit_now = False
            if close[i] > sig_high:
                exit_now = True
            elif close[i] < sig_low:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                sig_high = None
                sig_low = None

    return entries, exits