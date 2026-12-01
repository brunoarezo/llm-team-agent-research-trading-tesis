import pandas as pd
import numpy as np

PARAM_SPACE = {
    "low_lookback": (20, 120, "int"),
    "reclaim_bars": (1, 8, "int"),
    "max_hold": (6, 48, "int"),
    "stop_atr": (1.0, 2.5, "float"),
}


def indicators(df, low_lookback, reclaim_bars, max_hold, stop_atr):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    prev_low = low.shift(1).rolling(window=low_lookback, min_periods=low_lookback).min()
    prev_high = high.shift(1).rolling(window=low_lookback, min_periods=low_lookback).max()
    midpoint = (prev_low + prev_high) / 2.0

    breakdown = (low < prev_low).astype(float)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=low_lookback, min_periods=low_lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_low"] = prev_low
    out["prev_high"] = prev_high
    out["midpoint"] = midpoint
    out["breakdown"] = breakdown
    out["atr"] = atr
    return out


def generate_signals(df, low_lookback, reclaim_bars, max_hold, stop_atr):
    close = df["close"]
    n = len(df)

    ind = indicators(df, low_lookback, reclaim_bars, max_hold, stop_atr)
    prev_low = ind["prev_low"]
    midpoint = ind["midpoint"]
    breakdown = ind["breakdown"]
    atr = ind["atr"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    low_arr = df["low"].to_numpy()
    prev_low_arr = prev_low.to_numpy()
    midpoint_arr = midpoint.to_numpy()
    breakdown_arr = breakdown.to_numpy()
    atr_arr = atr.to_numpy()

    in_position = False
    position_entry_idx = -1
    target_price = np.nan
    invalidation_level = np.nan
    stop_level = np.nan

    pending_breakdown_idx = -1
    breakdown_low = np.nan
    breakdown_prev_low = np.nan

    for i in range(n):
        if not in_position:
            # check for new breakdown event (reset tracking to the most recent one)
            if breakdown_arr[i] == 1.0 and not np.isnan(prev_low_arr[i]):
                pending_breakdown_idx = i
                breakdown_low = low_arr[i]
                breakdown_prev_low = prev_low_arr[i]
            elif pending_breakdown_idx != -1:
                # update running low of the breakdown episode
                if low_arr[i] < breakdown_low:
                    breakdown_low = low_arr[i]

            # check for reclaim within reclaim_bars of pending breakdown
            if pending_breakdown_idx != -1:
                bars_since = i - pending_breakdown_idx
                if bars_since >= 1 and bars_since <= reclaim_bars:
                    if close_arr[i] > breakdown_prev_low:
                        # reclaim confirmed -> enter long
                        entries.iloc[i] = True
                        in_position = True
                        position_entry_idx = i
                        target_price = midpoint_arr[pending_breakdown_idx]
                        invalidation_level = breakdown_low
                        if not np.isnan(atr_arr[pending_breakdown_idx]):
                            stop_level = breakdown_low - stop_atr * atr_arr[pending_breakdown_idx]
                        else:
                            stop_level = -np.inf
                        pending_breakdown_idx = -1
                elif bars_since > reclaim_bars:
                    # signal expired
                    pending_breakdown_idx = -1
        else:
            bars_held = i - position_entry_idx
            exit_now = False
            if not np.isnan(target_price) and close_arr[i] >= target_price:
                exit_now = True
            if not np.isnan(invalidation_level) and close_arr[i] < invalidation_level:
                exit_now = True
            if not np.isnan(stop_level) and close_arr[i] < stop_level:
                exit_now = True
            if bars_held >= max_hold:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                position_entry_idx = -1
                target_price = np.nan
                invalidation_level = np.nan
                stop_level = np.nan
                pending_breakdown_idx = -1

    return entries, exits