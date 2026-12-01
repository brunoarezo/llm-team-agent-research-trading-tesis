import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "contr_mult": (0.3, 0.9, "float"),
    "ma_n": (10, 100, "int"),
    "exp_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, contr_mult, ma_n, exp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    range_ = high - low
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = range_
    out["true_range"] = tr
    out["atr"] = atr
    out["ma"] = ma
    out["volume"] = volume
    out["contraction_threshold"] = contr_mult * atr
    out["expansion_threshold"] = exp_mult * atr
    return out


def generate_signals(df, atr_n, contr_mult, ma_n, exp_mult, hold_max):
    ind = indicators(df, atr_n, contr_mult, ma_n, exp_mult, hold_max)

    range_ = ind["range"]
    atr = ind["atr"]
    ma = ind["ma"]
    volume = df["volume"]
    close = df["close"]

    range_t1 = range_.shift(1)
    range_t2 = range_.shift(2)
    atr_t1 = atr.shift(1)
    atr_t2 = atr.shift(2)
    volume_t1 = volume.shift(1)
    volume_t2 = volume.shift(2)
    close_t1 = close.shift(1)
    ma_t1 = ma.shift(1)

    contraction_t1 = range_t1 < contr_mult * atr_t1
    contraction_t2 = range_t2 < contr_mult * atr_t2
    narrowing = range_t1 < range_t2
    volume_declining = volume_t1 < volume_t2
    trend_filter = close_t1 > ma_t1

    entries = (
        contraction_t1
        & contraction_t2
        & narrowing
        & volume_declining
        & trend_filter
    ).fillna(False)

    bar_pos = pd.Series(np.arange(len(df)), index=df.index)
    entry_bar_pos = bar_pos.where(entries).ffill()
    bars_since_entry = bar_pos - entry_bar_pos
    hold_exit = (bars_since_entry >= hold_max) & entry_bar_pos.notna()

    expansion_exit = (range_ > exp_mult * atr).fillna(False)

    exits = (hold_exit.fillna(False) | expansion_exit).astype(bool)
    entries = entries.astype(bool)

    return entries, exits