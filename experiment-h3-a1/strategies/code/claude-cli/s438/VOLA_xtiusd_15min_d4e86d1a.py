import pandas as pd
import numpy as np

PARAM_SPACE = {
    "nr_len": (5, 20, "int"),
    "atr_len": (10, 40, "int"),
    "breakout_buffer": (0.0, 0.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "max_hold": (4, 30, "int"),
}


def indicators(df, nr_len, atr_len, breakout_buffer, stop_atr, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_len, min_periods=atr_len).mean()

    rolling_min_range = bar_range.rolling(window=nr_len, min_periods=nr_len).min()
    is_narrowest = (bar_range <= rolling_min_range + 1e-12)

    narrow_high = high.where(is_narrowest)
    narrow_high_ffill = narrow_high.ffill()

    breakout_level = narrow_high_ffill + breakout_buffer * atr

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["true_range"] = true_range
    out["atr"] = atr
    out["rolling_min_range"] = rolling_min_range
    out["is_narrowest"] = is_narrowest
    out["narrow_high_ffill"] = narrow_high_ffill
    out["breakout_level"] = breakout_level
    return out


def generate_signals(df, nr_len, atr_len, breakout_buffer, stop_atr, max_hold):
    ind = indicators(df, nr_len, atr_len, breakout_buffer, stop_atr, max_hold)

    close = df["close"]
    atr = ind["atr"]
    breakout_level_prev = ind["breakout_level"].shift(1)

    entries = (close > breakout_level_prev) & breakout_level_prev.notna() & atr.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_price = entry_price - stop_atr * entry_atr
            if close_arr[i] <= stop_price or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits