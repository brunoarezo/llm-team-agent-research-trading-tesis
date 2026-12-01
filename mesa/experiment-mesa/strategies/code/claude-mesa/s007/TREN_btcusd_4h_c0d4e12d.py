import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_lo": (0.5, 1.4, "float"),
    "z_hi": (1.5, 2.8, "float"),
    "qv_lo": (0.2, 0.65, "float"),
}

N_LEN = 12
HOLD_MAX = 18
TRAIL_LOOKBACK = 6
VOL_WINDOW = 250
QV_WINDOW = 500


def indicators(df, z_lo, z_hi, qv_lo):
    close = df["close"]
    volume = df["volume"]

    r_12 = close / close.shift(N_LEN) - 1.0

    sigma_12 = r_12.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std()

    z_score = r_12 / sigma_12.replace(0.0, np.nan)

    vol_med_12 = volume.rolling(N_LEN, min_periods=N_LEN).median()
    vol_med_250 = volume.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).median()
    v_rel = vol_med_12 / vol_med_250.replace(0.0, np.nan)

    qv_threshold = v_rel.rolling(QV_WINDOW, min_periods=QV_WINDOW).quantile(qv_lo)

    trail_stop = df["low"].rolling(TRAIL_LOOKBACK, min_periods=TRAIL_LOOKBACK).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["r_12"] = r_12
    out["sigma_12"] = sigma_12
    out["z_score"] = z_score
    out["v_rel"] = v_rel
    out["qv_threshold"] = qv_threshold
    out["trail_stop"] = trail_stop
    out["z_lo_val"] = z_lo
    out["z_hi_val"] = z_hi
    return out


def generate_signals(df, z_lo, z_hi, qv_lo):
    ind = indicators(df, z_lo, z_hi, qv_lo)
    n = len(df)

    z_score = ind["z_score"]
    v_rel = ind["v_rel"]
    qv_threshold = ind["qv_threshold"]
    trail_stop = ind["trail_stop"]
    low = df["low"]

    cond_z = (z_score >= z_lo) & (z_score <= z_hi)
    cond_v = v_rel > qv_threshold
    qualifies = (cond_z & cond_v).fillna(False)

    # Entry fires on the bar AFTER a qualifying bar (entry at open of next bar).
    raw_trigger = qualifies.shift(1).fillna(False)

    index = df.index
    is_midnight = pd.Series(False, index=index)
    try:
        hours = index.hour
        is_midnight = pd.Series(hours == 0, index=index)
    except Exception:
        pass

    entries = pd.Series(False, index=index)
    exits = pd.Series(False, index=index)

    in_position = False
    bars_held = 0
    entry_i = -1

    for i in range(n):
        if in_position:
            bars_held += 1
            close_i = df["close"].iloc[i]
            stop_level = trail_stop.iloc[i]
            hit_trail = (not pd.isna(stop_level)) and (close_i < stop_level)
            hit_time = bars_held >= HOLD_MAX

            if hit_trail or hit_time:
                exit_idx = i + 1
                if exit_idx < n:
                    if bool(is_midnight.iloc[exit_idx]) and (exit_idx + 1) < n:
                        exit_idx = exit_idx + 1
                    exits.iloc[exit_idx] = True
                    in_position = False
                    bars_held = 0
                else:
                    # No more bars to execute exit on; close at current bar end.
                    exits.iloc[i] = True
                    in_position = False
                    bars_held = 0
            continue

        if raw_trigger.iloc[i] and not in_position:
            if bool(is_midnight.iloc[i]):
                continue
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_i = i

    return entries, exits