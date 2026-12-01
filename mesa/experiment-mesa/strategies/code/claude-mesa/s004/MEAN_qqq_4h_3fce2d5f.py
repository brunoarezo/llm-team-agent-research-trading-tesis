import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "zthr": (0.5, 2.5, "float"),
    "anchor_n": (5, 50, "int"),
    "exit_frac": (0.3, 1.5, "float"),
    "max_hold": (3, 24, "int"),
}


def indicators(df, zthr, anchor_n, exit_frac, max_hold):
    close = df["close"]
    anchor = close.rolling(anchor_n).mean()
    dev = close / anchor - 1.0
    dev_std = dev.rolling(100).std()
    z = dev / dev_std

    out = pd.DataFrame(index=df.index)
    out["anchor"] = anchor
    out["dev"] = dev
    out["dev_std"] = dev_std
    out["z"] = z
    return out


def generate_signals(df, zthr, anchor_n, exit_frac, max_hold):
    close = df["close"]
    ind = indicators(df, zthr, anchor_n, exit_frac, max_hold)
    z = ind["z"]
    dev = ind["dev"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None
    dev_entry = None
    bars_in_trade = 0

    z_vals = z.values
    dev_vals = dev.values
    close_vals = close.values

    for i in range(n):
        if not in_position:
            if not math.isnan(z_vals[i]) and z_vals[i] <= -zthr:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                dev_entry = abs(dev_vals[i])
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            target = entry_price * (1 + exit_frac * dev_entry)
            invalid = entry_price * (1 - 1.25 * dev_entry)
            cur_close = close_vals[i]

            hit_target = cur_close >= target
            hit_invalid = cur_close <= invalid
            hit_time = bars_in_trade >= max_hold

            if hit_target or hit_invalid or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                dev_entry = None
                bars_in_trade = 0

    return entries, exits