import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_len": (5, 30, "int"),
    "slow_len": (30, 100, "int"),
    "pb_min": (0.2, 1.2, "float"),
    "pb_max": (1.2, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, fast_len, slow_len, pb_min, pb_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(fast_len).mean()
    slow_ma = close.rolling(slow_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_fast = tr.rolling(fast_len).mean()

    roll_high_fast = high.rolling(fast_len).max()

    pullback = roll_high_fast - close
    pullback_atr = pullback / atr_fast.replace(0, np.nan)

    structure_up = (fast_ma > slow_ma) & (close > slow_ma)
    structure_intact = low > slow_ma

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["atr_fast"] = atr_fast
    out["roll_high_fast"] = roll_high_fast
    out["pullback"] = pullback
    out["pullback_atr"] = pullback_atr
    out["structure_up"] = structure_up
    out["structure_intact"] = structure_intact

    return out


def generate_signals(df, fast_len, slow_len, pb_min, pb_max, hold_max):
    ind = indicators(df, fast_len, slow_len, pb_min, pb_max, hold_max)

    structure_up = ind["structure_up"].fillna(False)
    structure_intact = ind["structure_intact"].fillna(False)
    pullback_atr = ind["pullback_atr"]

    pullback_ok = (pullback_atr >= pb_min) & (pullback_atr <= pb_max)
    pullback_ok = pullback_ok.fillna(False)

    entries = structure_up & pullback_ok & structure_intact
    entries = entries.fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    slow_ma = ind["slow_ma"].to_numpy()
    roll_high_fast = ind["roll_high_fast"].to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_high = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(target_high)) and close[i] >= target_high
            broke_structure = (not np.isnan(slow_ma[i])) and close[i] < slow_ma[i]
            timed_out = bars_held >= hold_max

            if hit_target or broke_structure or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_high = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_high = roll_high_fast[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits