import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, donchian_n, vol_n, vol_mult, hold_bars):
    prev_high = df["high"].shift(1).rolling(donchian_n).max()
    prev_low = df["low"].shift(1).rolling(donchian_n).min()
    vol_avg = df["volume"].shift(1).rolling(vol_n).mean()
    vol_ratio = df["volume"] / vol_avg

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = prev_high
    out["donchian_lower"] = prev_low
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["breakout"] = df["close"] > prev_high
    out["vol_confirm"] = df["volume"] > (vol_mult * vol_avg)
    return out


def generate_signals(df, donchian_n, vol_n, vol_mult, hold_bars):
    ind = indicators(df, donchian_n, vol_n, vol_mult, hold_bars)

    raw_entry = ind["breakout"] & ind["vol_confirm"]
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    donchian_lower_vals = ind["donchian_lower"].values
    raw_entry_vals = raw_entry.values
    close_vals = df["close"].values

    in_position = False
    entry_idx = -1
    invalidation_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            time_exit = bars_held >= hold_bars
            invalid_exit = (not np.isnan(invalidation_level)) and (close_vals[i] < invalidation_level)
            if time_exit or invalid_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                invalidation_level = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                invalidation_level = donchian_lower_vals[i]

    return entries, exits