import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "exp_mult": (1.2, 2.5, "float"),
    "close_pos": (0.45, 0.8, "float"),
    "sma_n": (30, 80, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, atr_n, exp_mult, close_pos, sma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    range_bar = high - low
    range_pos = (close - low) / range_bar.replace(0, np.nan)

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["range_pos"] = range_pos
    out["sma"] = sma
    out["expansion_ratio"] = true_range / atr_prev.replace(0, np.nan)
    return out


def generate_signals(df, atr_n, exp_mult, close_pos, sma_n, hold_max):
    ind = indicators(df, atr_n, exp_mult, close_pos, sma_n, hold_max)

    expansion = ind["true_range"] > exp_mult * ind["atr_prev"]
    upper_half = ind["range_pos"] > close_pos
    below_sma = df["close"] < ind["sma"]

    entries_raw = expansion & upper_half & below_sma & ind["atr_prev"].notna() & ind["sma"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1

    vol_normalized = ind["true_range"] < ind["atr_prev"]

    for i in range(n):
        if not in_position:
            if bool(entries_raw.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                entry_idx = i
        else:
            bars_held = i - entry_idx
            cond_vol = bool(vol_normalized.iloc[i]) if not pd.isna(ind["atr_prev"].iloc[i]) else False
            cond_hold = bars_held >= hold_max
            if cond_vol or cond_hold:
                exits.iloc[i] = True
                in_position = False

    return entries, exits