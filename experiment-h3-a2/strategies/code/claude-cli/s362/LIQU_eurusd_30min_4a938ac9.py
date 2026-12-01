import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "close_pos": (0.5, 0.75, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_period, range_mult, close_pos, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr_prev

    low_prev = low.shift(1)
    made_new_low = (low < low_prev).astype(float)

    close_position = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["made_new_low"] = made_new_low
    out["close_position"] = close_position
    return out


def generate_signals(df, atr_period, range_mult, close_pos, hold_max):
    ind = indicators(df, atr_period, range_mult, close_pos, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    cond_range = ind["range_ratio"] >= range_mult
    cond_down = ind["made_new_low"] == 1.0
    cond_close = ind["close_position"] >= close_pos

    entries = (cond_range & cond_down & cond_close).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        signal_high = high_arr[i]
        signal_low = low_arr[i]
        end = min(i + hold_max, n - 1)
        exit_j = end
        for j in range(i + 1, end + 1):
            if close_arr[j] >= signal_high or close_arr[j] <= signal_low:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits