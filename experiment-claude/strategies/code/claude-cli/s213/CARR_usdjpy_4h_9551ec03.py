import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_long": (80, 250, "int"),
    "lookback_max": (10, 60, "int"),
    "pull_min": (0.1, 1.0, "float"),
    "pull_max": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, sma_long, lookback_max, pull_min, pull_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(sma_long, min_periods=sma_long).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    roll_max = high.rolling(lookback_max, min_periods=lookback_max).max()
    roll_max_prev = roll_max.shift(1)

    pullback_price = roll_max_prev - close
    pullback_atr = pullback_price / atr14

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma
    out["atr14"] = atr14
    out["roll_max_prev"] = roll_max_prev
    out["pullback_atr"] = pullback_atr
    out["struct_intact"] = close > sma
    out["resuming"] = close > prev_close
    return out


def generate_signals(df, sma_long, lookback_max, pull_min, pull_max, hold_max):
    ind = indicators(df, sma_long, lookback_max, pull_min, pull_max, hold_max)
    close = df["close"]

    struct_intact = ind["struct_intact"]
    shallow_pullback = (ind["pullback_atr"] >= pull_min) & (ind["pullback_atr"] <= pull_max)
    resuming = ind["resuming"]

    valid = ind["sma_long"].notna() & ind["atr14"].notna() & ind["roll_max_prev"].notna()

    entries = struct_intact & shallow_pullback & resuming & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_target = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = ind["sma_long"].to_numpy()
    target_arr = ind["roll_max_prev"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(entry_target)) and close_arr[i] >= entry_target
            below_sma = (not np.isnan(sma_arr[i])) and close_arr[i] < sma_arr[i]
            timed_out = bars_held >= hold_max

            if hit_target or below_sma or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_target = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_target = target_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits