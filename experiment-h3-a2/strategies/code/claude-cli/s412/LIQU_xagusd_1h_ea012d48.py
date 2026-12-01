import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (10, 90, "int"),
    "drop_sigma": (1.0, 3.0, "float"),
    "tick_mult": (1.1, 2.5, "float"),
    "take_atr": (0.5, 2.5, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, vol_win, drop_sigma, tick_mult, take_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1.0
    vol = ret.rolling(vol_win).std()

    vol_mean60 = volume.rolling(60).mean()
    vol_ratio = volume / vol_mean60

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    drop_threshold = -drop_sigma * vol
    drop_condition = ret <= drop_threshold
    tick_condition = vol_ratio > tick_mult
    recovery_condition = close_pos > 0.25

    raw_signal = drop_condition & tick_condition & recovery_condition

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["raw_signal"] = raw_signal.astype(float)
    out["take_level_mult"] = take_atr * vol
    return out


def generate_signals(df, vol_win, drop_sigma, tick_mult, take_atr, hold_max):
    close = df["close"]
    ind = indicators(df, vol_win, drop_sigma, tick_mult, take_atr, hold_max)

    raw_signal = ind["raw_signal"].fillna(0).astype(bool)
    vol = ind["vol"]

    # Shift one bar: decide on closed bar, act on the next bar's open/close.
    entry_signal = raw_signal.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    take_level = np.nan

    close_vals = close.values
    vol_vals = vol.values
    entry_sig_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i
                vol_at_entry = vol_vals[i - 1] if i > 0 and not np.isnan(vol_vals[i - 1]) else 0.0
                take_level = entry_price * (1.0 + take_atr * vol_at_entry)
        else:
            bars_held = i - entry_idx
            hit_take = close_vals[i] >= take_level
            hit_time = bars_held >= hold_max
            if hit_take or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
                take_level = np.nan

    return entries, exits