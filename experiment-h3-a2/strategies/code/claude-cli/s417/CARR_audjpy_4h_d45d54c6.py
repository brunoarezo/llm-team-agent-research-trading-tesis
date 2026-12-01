import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 220, "int"),
    "mom_len": (4, 35, "int"),
    "hold_max": (15, 100, "int"),
}


def indicators(df, ma_len, mom_len, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()
    mom = close.pct_change(mom_len)
    midpoint = (high + low) / 2.0
    upper_half = close > midpoint

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["mom"] = mom
    out["midpoint"] = midpoint
    out["upper_half"] = upper_half.astype(float)
    out["above_sma"] = (close > sma).astype(float)
    out["mom_positive"] = (mom > 0).astype(float)
    return out


def generate_signals(df, ma_len, mom_len, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()
    mom = close.pct_change(mom_len)
    midpoint = (high + low) / 2.0

    above_sma = close > sma
    mom_positive = mom > 0
    upper_half = close > midpoint

    raw_entry = above_sma & mom_positive & upper_half
    entry_cond = raw_entry.shift(1).fillna(False)

    raw_exit_sma = close < sma
    raw_exit_mom = mom < 0
    exit_cond_signal = (raw_exit_sma | raw_exit_mom).shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_cond_signal.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits