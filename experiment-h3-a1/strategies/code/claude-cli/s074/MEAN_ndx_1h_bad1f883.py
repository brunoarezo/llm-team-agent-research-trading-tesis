import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "n_neg": (2, 6, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_ma, k_sigma, n_neg, hold_max):
    close = df["close"]
    open_ = df["open"]

    ma = close.rolling(n_ma).mean()
    ret = close.pct_change()
    sigma = ret.rolling(n_ma).std()

    lower_band = ma - k_sigma * sigma * close

    neg_bar = (close < open_).astype(int)
    neg_count = neg_bar.rolling(n_neg).sum()
    all_neg = neg_count == n_neg

    dist_to_band = close - lower_band

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sigma"] = sigma
    out["lower_band"] = lower_band
    out["dist_to_band"] = dist_to_band
    out["neg_count"] = neg_count
    out["all_neg"] = all_neg.astype(float)

    return out


def generate_signals(df, n_ma, k_sigma, n_neg, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, k_sigma, n_neg, hold_max)

    below_band = close < ind["lower_band"]
    all_neg = ind["all_neg"] == 1.0

    raw_entry = (below_band & all_neg).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    ma = ind["ma"]

    for i in range(len(df)):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            back_above_ma = pd.notna(ma.iloc[i]) and close.iloc[i] > ma.iloc[i]
            if back_above_ma or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits