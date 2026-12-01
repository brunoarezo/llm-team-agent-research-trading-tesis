import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "don_len": (20, 90, "int"),
    "vol_len": (10, 60, "int"),
    "vol_k": (1.0, 2.5, "float"),
    "hold_bars": (60, 260, "int"),
}


def indicators(df, don_len, vol_len, vol_k, hold_bars):
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    donchian_high = high.shift(1).rolling(window=don_len, min_periods=don_len).max()
    close_sma = close.rolling(window=don_len, min_periods=don_len).mean()
    vol_sma = volume.rolling(window=vol_len, min_periods=vol_len).mean()
    vol_ratio = volume / vol_sma

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["close_sma"] = close_sma
    out["vol_sma"] = vol_sma
    out["vol_ratio"] = vol_ratio
    out["breakout_raw"] = close - donchian_high
    out["structural_gap"] = close - close_sma
    return out


def generate_signals(df, don_len, vol_len, vol_k, hold_bars):
    ind = indicators(df, don_len, vol_len, vol_k, hold_bars)

    breakout = df["close"] > ind["donchian_high"]
    participation = df["volume"] > (vol_k * ind["vol_sma"])
    raw_entry = breakout & participation & ind["donchian_high"].notna() & ind["vol_sma"].notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = df["close"].values
    close_sma_vals = ind["close_sma"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            structural_break = (not np.isnan(close_sma_vals[i])) and (close_vals[i] < close_sma_vals[i])
            time_exit = bars_held >= hold_bars
            if structural_break or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
            continue

        if raw_entry_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits