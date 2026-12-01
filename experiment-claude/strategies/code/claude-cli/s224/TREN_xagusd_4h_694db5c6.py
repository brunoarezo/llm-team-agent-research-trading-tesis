import pandas as pd
import numpy as np

PARAM_SPACE = {
    "persist_n": (5, 30, "int"),
    "persist_frac": (0.55, 0.85, "float"),
    "exit_n": (5, 40, "int"),
    "exit_frac": (0.35, 0.55, "float"),
}


def indicators(df, persist_n, persist_frac, exit_n, exit_frac):
    close = df["close"]
    volume = df["volume"]

    up_close = (close > close.shift(1)).astype(float)

    up_fraction = up_close.rolling(persist_n).mean()

    close_change = close - close.shift(persist_n)

    vol_fast = volume.rolling(persist_n).mean()
    vol_slow = volume.rolling(4 * persist_n).mean()
    participation_ratio = vol_fast / vol_slow

    exit_channel_low = low_min = df["low"].rolling(exit_n).min().shift(1)

    exit_up_fraction = up_close.rolling(persist_n).mean()

    out = pd.DataFrame(index=df.index)
    out["up_fraction"] = up_fraction
    out["close_change"] = close_change
    out["vol_fast"] = vol_fast
    out["vol_slow"] = vol_slow
    out["participation_ratio"] = participation_ratio
    out["exit_channel_low"] = exit_channel_low
    out["exit_up_fraction"] = exit_up_fraction
    return out


def generate_signals(df, persist_n, persist_frac, exit_n, exit_frac):
    ind = indicators(df, persist_n, persist_frac, exit_n, exit_frac)
    close = df["close"]

    cond_persist = ind["up_fraction"] >= persist_frac
    cond_higher = close > close.shift(persist_n)
    cond_participation = ind["vol_fast"] > ind["vol_slow"]

    entries = cond_persist & cond_higher & cond_participation
    entries = entries.fillna(False)

    cond_channel_exit = close < ind["exit_channel_low"]
    cond_persist_exhausted = ind["exit_up_fraction"] < exit_frac

    exits = cond_channel_exit | cond_persist_exhausted
    exits = exits.fillna(False)

    return entries, exits