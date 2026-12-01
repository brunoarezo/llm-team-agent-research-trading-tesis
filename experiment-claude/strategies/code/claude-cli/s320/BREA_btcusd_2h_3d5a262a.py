import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (5, 30, "int"),
    "vol_n": (5, 30, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_n": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_n, vol_n, vol_mult, exit_n, hold_max):
    prior_high = df["high"].shift(1).rolling(donchian_n).max()
    prior_low = df["low"].shift(1).rolling(exit_n).min()
    vol_avg = df["volume"].shift(1).rolling(vol_n).mean()
    vol_ratio = df["volume"] / vol_avg

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["vol_mult_threshold"] = vol_mult
    return out


def generate_signals(df, donchian_n, vol_n, vol_mult, exit_n, hold_max):
    ind = indicators(df, donchian_n, vol_n, vol_mult, exit_n, hold_max)

    breakout = df["close"] > ind["prior_high"]
    vol_confirm = df["volume"] > (vol_mult * ind["vol_avg"])
    entries = (breakout & vol_confirm).fillna(False)

    exit_breakdown = (df["close"] < ind["prior_low"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    exit_breakdown_arr = exit_breakdown.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if exit_breakdown_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits