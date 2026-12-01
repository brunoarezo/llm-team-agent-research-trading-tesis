import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_trend": (40, 200, "int"),
    "vr_in": (0.5, 1.0, "float"),
    "hold": (6, 36, "int"),
}


def indicators(df, w_trend, vr_in, hold):
    close = df["close"]

    ema = close.ewm(span=w_trend, adjust=False).mean()
    ema_slope_pos = ema > ema.shift(6)

    log_ret = np.log(close / close.shift(1))
    vol_short = log_ret.rolling(12).std()
    vol_long = log_ret.rolling(w_trend).std()
    vol_ratio = vol_short / vol_long

    hour = df.index.hour
    operable = pd.Series(hour != 0, index=df.index)

    above_ema = close > ema
    quiet_regime = vol_ratio < vr_in

    trend_state = above_ema & ema_slope_pos & quiet_regime & operable

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["ema_slope_pos"] = ema_slope_pos.astype(float)
    out["vol_short"] = vol_short
    out["vol_long"] = vol_long
    out["vol_ratio"] = vol_ratio
    out["operable"] = operable.astype(float)
    out["trend_state"] = trend_state.astype(float)
    return out


def generate_signals(df, w_trend, vr_in, hold):
    close = df["close"]

    ema = close.ewm(span=w_trend, adjust=False).mean()
    ema_slope_pos = ema > ema.shift(6)

    log_ret = np.log(close / close.shift(1))
    vol_short = log_ret.rolling(12).std()
    vol_long = log_ret.rolling(w_trend).std()
    vol_ratio = vol_short / vol_long

    hour = df.index.hour
    operable = pd.Series(hour != 0, index=df.index)

    above_ema = close > ema
    quiet_regime = vol_ratio < vr_in

    trend_state = above_ema & ema_slope_pos & quiet_regime
    trend_state_prev = trend_state.shift(1).fillna(False)

    first_cross = trend_state & (~trend_state_prev)

    entries = (first_cross & operable).fillna(False)

    below_ema = close < ema
    broken_regime = vol_ratio > 1.6
    exit_condition_raw = (below_ema | broken_regime).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    operable_arr = operable.to_numpy()
    exit_cond_arr = exit_condition_raw.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            time_exit_due = bars_since_entry >= hold

            if not operable_arr[i]:
                if pending_exit or time_exit_due or exit_cond_arr[i]:
                    pending_exit = True
                continue

            if pending_exit or time_exit_due or exit_cond_arr[i]:
                exits_arr[i] = True
                in_position = False
                pending_exit = False
                entry_idx = -1
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            pending_exit = False

    entries_out = pd.Series(entries_arr, index=df.index)
    exits_out = pd.Series(exits_arr, index=df.index)

    return entries_out, exits_out