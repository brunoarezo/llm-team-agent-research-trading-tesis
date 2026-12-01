import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (15, 70, "int"),
    "shock_mult": (1.0, 3.5, "float"),
    "exit_frac": (0.3, 0.75, "float"),
}


def indicators(df, lookback, shock_mult, exit_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_4h = close.pct_change()
    cum_ret_3 = close.pct_change(3)

    std_ret = ret_4h.rolling(lookback).std()

    roll_high = high.rolling(lookback).max()
    roll_low = low.rolling(lookback).min()
    range_hl = (roll_high - roll_low).replace(0, np.nan)

    rel_pos = (close - roll_low) / range_hl

    shock_threshold = -shock_mult * std_ret

    out = pd.DataFrame(index=df.index)
    out["cum_ret_3"] = cum_ret_3
    out["std_ret"] = std_ret
    out["shock_threshold"] = shock_threshold
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["range_hl"] = range_hl
    out["rel_pos"] = rel_pos
    out["exit_frac"] = exit_frac
    return out


def generate_signals(df, lookback, shock_mult, exit_frac):
    ind = indicators(df, lookback, shock_mult, exit_frac)

    close = df["close"]

    shock_condition = ind["cum_ret_3"] < ind["shock_threshold"]
    low_decile_condition = ind["rel_pos"] <= 0.10

    entries = (shock_condition & low_decile_condition).fillna(False)

    # Record the range (high/low over the lookback window ending just before entry)
    # at each entry, then hold until price recovers exit_frac of that range.
    entry_roll_low = ind["roll_low"].where(entries).ffill()
    entry_roll_high = ind["roll_high"].where(entries).ffill()
    entry_range = (entry_roll_high - entry_roll_low).replace(0, np.nan)

    recovery_level = entry_roll_low + exit_frac * entry_range
    exits_raw = (close >= recovery_level).fillna(False)

    # Only allow exit after an entry has occurred (avoid exits before any position exists)
    had_entry = entries.cumsum() > 0
    exits = (exits_raw & had_entry) & (~entries)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits