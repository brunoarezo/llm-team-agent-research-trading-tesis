import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 100, "int"),
    "drop_bars": (2, 8, "int"),
    "drop_atr": (1.0, 4.0, "float"),
    "target_atr": (0.5, 2.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, atr_len, drop_bars, drop_atr, target_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    close_shift = close.shift(drop_bars)
    dd = (close - close_shift) / atr

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["dd"] = dd
    out["close_pos"] = close_pos
    return out


def generate_signals(df, atr_len, drop_bars, drop_atr, target_atr, hold_bars):
    ind = indicators(df, atr_len, drop_bars, drop_atr, target_atr, hold_bars)
    atr = ind["atr"]
    dd = ind["dd"]
    close_pos = ind["close_pos"]
    close = df["close"]

    valid = atr.notna() & dd.notna() & close_pos.notna()

    raw_entry = valid & (dd <= -drop_atr) & (close_pos > 0.25)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            target_hit = close_vals[i] >= entry_price + target_atr * entry_atr
            time_hit = bars_held >= hold_bars
            if target_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]

    return entries, exits