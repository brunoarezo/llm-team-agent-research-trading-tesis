import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (24, 72, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_max": (4, 12, "int"),
    "close_pos": (0.5, 0.85, "float"),
}


def indicators(df, lookback, range_mult, vol_mult, hold_max, close_pos):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    true_range = high - low

    rolling_min_low = low.rolling(window=lookback, min_periods=lookback).min()
    is_new_low = low <= rolling_min_low

    avg_range = true_range.rolling(window=lookback, min_periods=lookback).mean().shift(1)
    range_ratio = true_range / avg_range

    avg_volume = volume.rolling(window=lookback, min_periods=lookback).mean().shift(1)
    volume_ratio = volume / avg_volume

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["rolling_min_low"] = rolling_min_low
    out["is_new_low"] = is_new_low.astype(float)
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["avg_volume"] = avg_volume
    out["volume_ratio"] = volume_ratio
    out["close_position"] = close_position

    return out


def generate_signals(df, lookback, range_mult, vol_mult, hold_max, close_pos):
    ind = indicators(df, lookback, range_mult, vol_mult, hold_max, close_pos)

    sweep_condition = ind["is_new_low"].astype(bool)
    absorption_condition = ind["close_position"] >= close_pos
    violent_range_condition = ind["range_ratio"] >= range_mult
    volume_condition = ind["volume_ratio"] >= vol_mult

    valid = (
        ind["avg_range"].notna()
        & ind["avg_volume"].notna()
        & ind["rolling_min_low"].notna()
        & ind["close_position"].notna()
    )

    entry_condition = (
        sweep_condition
        & absorption_condition
        & violent_range_condition
        & volume_condition
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    entry_cond_arr = entry_condition.values

    in_position = False
    entry_idx = -1
    entry_bar_high = np.nan
    entry_bar_low = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_bar_high = high[i]
                entry_bar_low = low[i]
        else:
            bars_held = i - entry_idx
            exit_now = False

            if close[i] > entry_bar_high:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif close[i] < entry_bar_low:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_high = np.nan
                entry_bar_low = np.nan

    return entries, exits