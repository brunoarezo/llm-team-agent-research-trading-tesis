import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_gap": (0.1, 2.5, "float"),
    "hold_bars": (2, 24, "int"),
    "close_pos_min": (0.3, 0.9, "float"),
}


def indicators(df, atr_n, k_gap, hold_bars, close_pos_min):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    bar_range = high - low
    atr = bar_range.rolling(atr_n).mean()
    atr_prev = atr.shift(1)

    close_prev = close.shift(1)
    gap = open_ - close_prev

    range_pos = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["close_prev"] = close_prev
    out["gap"] = gap
    out["gap_atr_ratio"] = gap / atr_prev
    out["range_pos"] = range_pos
    return out


def generate_signals(df, atr_n, k_gap, hold_bars, close_pos_min):
    ind = indicators(df, atr_n, k_gap, hold_bars, close_pos_min)
    close = df["close"]
    close_prev = ind["close_prev"]

    cond_gap = ind["gap"] >= (k_gap * ind["atr_prev"])
    cond_hold_gap = close > close_prev
    cond_upper_half = ind["range_pos"] > close_pos_min

    entries = (cond_gap & cond_hold_gap & cond_upper_half).fillna(False)

    exits_time = entries.shift(hold_bars, fill_value=False)

    ref_close = close_prev.where(entries)
    ref_close_ffill = ref_close.ffill(limit=hold_bars)
    exits_stop = (close < ref_close_ffill) & ref_close_ffill.notna()

    exits = (exits_time | exits_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits