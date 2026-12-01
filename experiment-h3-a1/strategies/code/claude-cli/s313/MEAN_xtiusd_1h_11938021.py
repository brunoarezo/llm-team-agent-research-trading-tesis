import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "drop_bars": (2, 12, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "exit_atr": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, drop_bars, k_atr, exit_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = high - low
    atr = tr.rolling(atr_n).mean()

    drop = close - close.shift(drop_bars)

    ret_1h = close.pct_change()
    realized_vol = ret_1h.rolling(atr_n).std()

    vol_rank = realized_vol.rolling(500, min_periods=atr_n).rank(pct=True)

    threshold = -k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["drop"] = drop
    out["threshold"] = threshold
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["exit_level_offset"] = exit_atr * atr
    return out


def generate_signals(df, atr_n, drop_bars, k_atr, exit_atr, hold_max):
    close = df["close"]

    ind = indicators(df, atr_n, drop_bars, k_atr, exit_atr, hold_max)
    atr = ind["atr"]
    drop = ind["drop"]
    threshold = ind["threshold"]
    vol_rank = ind["vol_rank"]

    valid = atr.notna() & drop.notna() & vol_rank.notna()

    entry_condition = (drop <= threshold) & (vol_rank < 0.9) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    close_vals = close.values
    atr_vals = atr.values
    cond_vals = entry_condition.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            target = entry_price + exit_atr * atr_vals[entry_idx]
            hit_target = (not np.isnan(target)) and (close_vals[i] >= target)
            hit_time = bars_held >= hold_max
            if hit_target or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
            continue

        if cond_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_idx = i

    return entries, exits