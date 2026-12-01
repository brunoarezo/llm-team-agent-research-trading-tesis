import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "v_frac": (0.4, 1.05, "float"),
    "k": (4, 12, "int"),
    "hold_bars": (4, 18, "int"),
}


def indicators(df, v_frac, k, hold_bars):
    close = df["close"]
    volume = df["volume"]
    hour = df.index.hour

    eligible_hour = pd.Series(
        np.isin(hour, [12, 16, 20]), index=df.index
    )

    # Rolling ordinal minimum of closes over last k closed bars (incl. current)
    rolling_min_close = close.rolling(window=k, min_periods=k).min()
    is_ordinal_min = (close <= rolling_min_close) & rolling_min_close.notna()

    # Rolling max of the k bars PRIOR to current bar (used later for exit condition)
    prior_k_max_close = close.shift(1).rolling(window=k, min_periods=k).max()

    # Hour-of-broker-specific rolling median volume over last 60 occurrences
    # of the same hour, computed on bars strictly prior to t.
    vol_by_hour = {}
    median_vol_same_hour = pd.Series(index=df.index, dtype=float)
    hour_arr = hour
    vol_arr = volume.values
    median_arr = np.full(len(df), np.nan)

    buffers = {}
    for h in [12, 16, 20]:
        buffers[h] = []

    for i in range(len(df)):
        h = hour_arr[i]
        if h in buffers:
            buf = buffers[h]
            if len(buf) >= 1:
                window = buf[-60:]
                median_arr[i] = np.median(window)
            buf.append(vol_arr[i])

    median_vol_same_hour = pd.Series(median_arr, index=df.index)

    vol_ratio = volume / median_vol_same_hour
    volume_depleted = volume <= (v_frac * median_vol_same_hour)

    out = pd.DataFrame(index=df.index)
    out["rolling_min_close"] = rolling_min_close
    out["is_ordinal_min"] = is_ordinal_min.astype(float)
    out["prior_k_max_close"] = prior_k_max_close
    out["median_vol_same_hour"] = median_vol_same_hour
    out["vol_ratio"] = vol_ratio
    out["volume_depleted"] = volume_depleted.astype(float)
    out["eligible_hour"] = eligible_hour.astype(float)

    return out


def generate_signals(df, v_frac, k, hold_bars):
    close = df["close"]
    hour = df.index.hour
    n = len(df)

    ind = indicators(df, v_frac, k, hold_bars)

    eligible_hour = ind["eligible_hour"] > 0
    is_ordinal_min = ind["is_ordinal_min"] > 0
    volume_depleted = ind["volume_depleted"] > 0
    prior_k_max_close = ind["prior_k_max_close"]
    median_vol_same_hour = ind["median_vol_same_hour"]

    entry_condition = (
        eligible_hour
        & is_ordinal_min
        & volume_depleted
        & median_vol_same_hour.notna()
        & prior_k_max_close.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    MAX_HOLD = 18
    hold_bars_eff = min(hold_bars, MAX_HOLD)

    close_vals = close.values
    hour_vals = hour
    entry_cond_vals = entry_condition.values
    prior_max_vals = prior_k_max_close.values

    in_position = False
    entry_idx = -1
    entry_prior_max = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_prior_max = prior_max_vals[i]
        else:
            bars_since_entry = i - entry_idx
            if bars_since_entry <= 0:
                continue

            # Condition A: reached max hold
            hit_hold = bars_since_entry >= hold_bars_eff

            # Condition B: close surpasses the max of the k closes prior to entry
            hit_breakout = (
                not np.isnan(entry_prior_max) and close_vals[i] > entry_prior_max
            )

            if hit_hold or hit_breakout:
                exit_i = i
                # Never exit on hour-0 bar: push to next bar's close
                if hour_vals[exit_i] == 0:
                    if exit_i + 1 < n:
                        exit_i = exit_i + 1
                    else:
                        exit_i = None

                if exit_i is not None:
                    exits.iloc[exit_i] = True
                    in_position = False
                    entry_idx = -1
                    entry_prior_max = np.nan
                # if exit_i is None (ran out of bars), stay in position until data ends

    return entries, exits