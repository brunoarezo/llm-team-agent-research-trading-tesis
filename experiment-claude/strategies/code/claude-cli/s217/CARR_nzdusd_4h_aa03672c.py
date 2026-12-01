import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 100, "int"),
    "pullback_len": (3, 20, "int"),
    "retro_frac": (0.2, 0.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, ma_len, pullback_len, retro_frac, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()
    roll_low = low.rolling(pullback_len, min_periods=pullback_len).min()
    roll_high = high.rolling(pullback_len, min_periods=pullback_len).max()
    threshold = roll_low + retro_frac * (roll_high - roll_low)

    out = pd.DataFrame(
        {
            "sma": sma,
            "roll_low": roll_low,
            "roll_high": roll_high,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, pullback_len, retro_frac, hold_bars):
    ind = indicators(df, ma_len, pullback_len, retro_frac, hold_bars)

    close = df["close"].to_numpy(dtype=float)
    sma = ind["sma"].to_numpy(dtype=float)
    threshold = ind["threshold"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if np.isnan(sma[i]) or np.isnan(threshold[i]):
            continue

        if not in_position:
            structure_up = close[i] > sma[i]
            shallow_pullback = close[i] < threshold[i]
            if structure_up and shallow_pullback:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            structure_broken = close[i] < sma[i]
            if bars_held >= hold_bars or structure_broken:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits