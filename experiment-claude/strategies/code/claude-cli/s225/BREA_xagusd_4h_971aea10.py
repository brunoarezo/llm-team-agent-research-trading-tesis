import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_n": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, donchian_n, vol_mult, exit_n, hold_max):
    prior_high = df["high"].shift(1).rolling(donchian_n).max()
    prior_low = df["low"].shift(1).rolling(exit_n).min()
    vol_avg = df["volume"].shift(1).rolling(donchian_n).mean()
    vol_ratio = df["volume"] / vol_avg

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["breakout_dist"] = df["close"] - prior_high
    return out


def generate_signals(df, donchian_n, vol_mult, exit_n, hold_max):
    ind = indicators(df, donchian_n, vol_mult, exit_n, hold_max)

    breakout = df["close"] > ind["prior_high"]
    vol_confirm = df["volume"] > (vol_mult * ind["vol_avg"])
    raw_entry = (breakout & vol_confirm).fillna(False)

    exit_break = (df["close"] < ind["prior_low"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    idx = df.index
    for i in range(len(idx)):
        ts = idx[i]
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_break.iloc[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits