import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dsd_win": (10, 30, "int"),
    "dsd_ref": (120, 350, "int"),
    "dsd_mult": (0.8, 1.4, "float"),
    "sma_win": (30, 120, "int"),
    "break_bars": (1, 4, "int"),
}


def indicators(df, dsd_win, dsd_ref, dsd_mult, sma_win, break_bars):
    close = df["close"]
    r = np.log(close / close.shift(1))

    neg_sq = np.minimum(r, 0.0) ** 2
    dsd = np.sqrt(neg_sq.rolling(window=dsd_win, min_periods=dsd_win).mean())

    dsd_med = dsd.rolling(window=dsd_ref, min_periods=dsd_ref).median()

    sma = close.rolling(window=sma_win, min_periods=sma_win).mean()

    threshold = dsd_mult * dsd_med

    below_sma = (close < sma).astype(int)
    consec_below = below_sma.groupby(
        (below_sma != below_sma.shift(1)).cumsum()
    ).cumsum()
    consec_below = consec_below.where(below_sma == 1, 0)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["dsd"] = dsd
    out["dsd_med"] = dsd_med
    out["dsd_threshold"] = threshold
    out["sma"] = sma
    out["close_above_sma"] = close > sma
    out["consec_below_sma"] = consec_below

    return out


def generate_signals(df, dsd_win, dsd_ref, dsd_mult, sma_win, break_bars):
    ind = indicators(df, dsd_win, dsd_ref, dsd_mult, sma_win, break_bars)

    dsd = ind["dsd"]
    threshold = ind["dsd_threshold"]
    close_above_sma = ind["close_above_sma"]
    consec_below_sma = ind["consec_below_sma"]

    valid = dsd.notna() & threshold.notna()

    dsd_contained = (dsd < threshold) & valid
    dsd_expanded = (dsd >= threshold) & valid

    entries = dsd_contained & close_above_sma
    entries = entries.fillna(False)

    sustained_break = consec_below_sma >= break_bars
    exits = (dsd_expanded | sustained_break).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits