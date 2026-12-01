import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_min": (5, 40, "int"),
    "atr_n": (5, 30, "int"),
    "k_atr": (0.8, 2.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_min, atr_n, k_atr, hold_max):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    prior_low = df["low"].shift(1).rolling(n_min, min_periods=n_min).min()

    sweep_depth = prior_low - df["low"]
    recovered = df["close"] - prior_low

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["prior_low"] = prior_low
    out["sweep_depth"] = sweep_depth
    out["recovered"] = recovered
    out["tr_over_atr"] = tr / atr
    return out


def generate_signals(df, n_min, atr_n, k_atr, hold_max):
    ind = indicators(df, n_min, atr_n, k_atr, hold_max)

    swept_below = df["low"] < ind["prior_low"]
    closed_above = df["close"] > ind["prior_low"]
    big_range = ind["true_range"] > (k_atr * ind["atr"])

    entries = (swept_below & closed_above & big_range).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_bar_high = np.nan
    bars_in_pos = 0
    in_pos = False

    close_vals = df["close"].values
    high_vals = df["high"].values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if close_vals[i] > entry_bar_high or bars_in_pos >= hold_max:
                exits_vals[i] = True
                in_pos = False
                entry_bar_high = np.nan
                bars_in_pos = 0

        if (not in_pos) and entries_vals[i]:
            in_pos = True
            entry_bar_high = high_vals[i]
            bars_in_pos = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits