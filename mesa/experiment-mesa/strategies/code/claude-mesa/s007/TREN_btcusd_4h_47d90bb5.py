import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_lo": (0.3, 1.2, "float"),
    "qv_hi": (0.25, 0.75, "float"),
}

N_LEN = 12
VOL_SHORT = 12
VOL_LONG_SIGMA = 250
VOL_LONG_VREL = 250
QV_WINDOW = 500
QV_LO_CONST = 0.05
HOLD_BARS = 18
TRAIL_LOOKBACK = 6


def indicators(df, z_lo, qv_hi):
    close = df["close"]
    volume = df["volume"]

    r_12 = close / close.shift(N_LEN) - 1.0
    sigma_12 = r_12.rolling(VOL_LONG_SIGMA, min_periods=VOL_LONG_SIGMA).std()
    z_mag = r_12 / sigma_12.replace(0.0, np.nan)

    med_short = volume.rolling(VOL_SHORT, min_periods=VOL_SHORT).median()
    med_long = volume.rolling(VOL_LONG_VREL, min_periods=VOL_LONG_VREL).median()
    v_rel = med_short / med_long.replace(0.0, np.nan)

    qv_hi_thresh = v_rel.rolling(QV_WINDOW, min_periods=QV_WINDOW).quantile(qv_hi)
    qv_lo_thresh = v_rel.rolling(QV_WINDOW, min_periods=QV_WINDOW).quantile(QV_LO_CONST)

    lowest_low_prev = df["low"].shift(1).rolling(TRAIL_LOOKBACK, min_periods=TRAIL_LOOKBACK).min()

    out = pd.DataFrame(index=df.index)
    out["r_12"] = r_12
    out["sigma_12"] = sigma_12
    out["z_mag"] = z_mag
    out["v_rel"] = v_rel
    out["qv_hi_thresh"] = qv_hi_thresh
    out["qv_lo_thresh"] = qv_lo_thresh
    out["lowest_low_prev"] = lowest_low_prev
    return out


def generate_signals(df, z_lo, qv_hi):
    ind = indicators(df, z_lo, qv_hi)
    idx = df.index

    mag_ok = ind["z_mag"] >= z_lo
    vol_ok = (ind["v_rel"] < ind["qv_hi_thresh"]) & (ind["v_rel"] > ind["qv_lo_thresh"])
    qualifies = (mag_ok & vol_ok).fillna(False)

    is_midnight = pd.Series(idx.hour == 0, index=idx) if hasattr(idx, "hour") else pd.Series(False, index=idx)
    is_4am = pd.Series(idx.hour == 4, index=idx) if hasattr(idx, "hour") else pd.Series(False, index=idx)

    raw_entry_signal = qualifies & (~is_midnight)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    qual_arr = raw_entry_signal.values
    midnight_arr = is_midnight.values
    fouram_arr = is_4am.values
    low_arr = df["low"].values
    lowest_low_prev_arr = ind["lowest_low_prev"].values

    in_position = False
    bars_held = 0
    pending_exit_at_4am = False

    for i in range(n):
        if in_position:
            bars_held += 1

            trail_hit = (not np.isnan(lowest_low_prev_arr[i])) and (df["close"].values[i] < lowest_low_prev_arr[i])
            time_hit = bars_held >= HOLD_BARS
            exit_trigger = trail_hit or time_hit

            if pending_exit_at_4am:
                if fouram_arr[i]:
                    exits[i] = True
                    in_position = False
                    bars_held = 0
                    pending_exit_at_4am = False
                else:
                    pending_exit_at_4am = True
                continue

            if exit_trigger:
                exec_idx = i + 1
                if exec_idx < n:
                    if midnight_arr[exec_idx]:
                        pending_exit_at_4am = True
                    else:
                        exits[exec_idx] = True
                        in_position = False
                        bars_held = 0
                continue

        else:
            if i >= 1 and qual_arr[i - 1]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s