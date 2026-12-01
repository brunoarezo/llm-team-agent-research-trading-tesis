import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, k, ma_n, hold_bars):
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

    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    bar_return = close - close.shift(1)
    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    mid_point = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["close_pos_in_range"] = close_pos_in_range
    out["ma"] = ma
    out["mid_point"] = mid_point
    out["threshold"] = k * atr
    return out


def generate_signals(df, atr_n, k, ma_n, hold_bars):
    ind = indicators(df, atr_n, k, ma_n, hold_bars)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = ind["atr"].notna() & ind["ma"].notna() & ind["close_pos_in_range"].notna()

    cond_stretch = (-ind["bar_return"]) > ind["threshold"]
    cond_lower_third = ind["close_pos_in_range"] <= (1.0 / 3.0)
    cond_below_ma = df["close"] < ind["ma"]

    raw_entry = valid & cond_stretch & cond_lower_third & cond_below_ma

    close = df["close"]
    mid_point = ind["mid_point"]

    n = len(df)
    in_position = False
    bars_in_trade = 0
    entry_mid = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)
    raw_entry_arr = raw_entry.to_numpy()
    close_arr = close.to_numpy()
    mid_arr = mid_point.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                in_position = True
                bars_in_trade = 0
                entry_mid = mid_arr[i]
                entries_arr[i] = True
        else:
            bars_in_trade += 1
            reached_mid = (
                not np.isnan(entry_mid) and close_arr[i] > entry_mid
            )
            timed_out = bars_in_trade >= hold_bars
            if reached_mid or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                entry_mid = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits