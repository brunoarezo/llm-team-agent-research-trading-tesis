import numpy as np
import pandas as pd

PARAM_SPACE = {
    "p": (2, 6, "int"),
    "k": (1.5, 4.0, "float"),
    "q": (1.5, 4.0, "float"),
    "hold_max": (10, 100, "int"),
    "s": (0.5, 3.0, "float"),
}


def indicators(df, p, k, q, hold_max, s):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    p = int(p)
    hold_max = int(hold_max)
    w = 480

    log_ret = np.log(close / close.shift(1))

    cum_ret_p = log_ret.rolling(p).sum()

    ret_std_w = cum_ret_p.rolling(w, min_periods=w // 4).std()

    vol_sum_p = volume.rolling(p).sum()
    vol_sum_mean_w = vol_sum_p.rolling(w, min_periods=w // 4).mean()

    crash_threshold = -k * ret_std_w
    is_crash = cum_ret_p < crash_threshold

    volume_threshold = q * vol_sum_mean_w
    is_volume_spike = vol_sum_p > volume_threshold

    cascade_event = (is_crash & is_volume_spike).fillna(False)

    cascade_recent = (
        cascade_event.shift(1).fillna(False)
        | cascade_event.shift(2).fillna(False)
        | cascade_event.shift(3).fillna(False)
    )

    is_green = close > open_

    sma48 = close.rolling(48, min_periods=1).mean()

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr96 = true_range.rolling(96, min_periods=1).mean()

    out = pd.DataFrame(index=df.index)
    out["cum_ret_p"] = cum_ret_p
    out["ret_std_w"] = ret_std_w
    out["crash_threshold"] = crash_threshold
    out["vol_sum_p"] = vol_sum_p
    out["vol_sum_mean_w"] = vol_sum_mean_w
    out["volume_threshold"] = volume_threshold
    out["cascade_event"] = cascade_event.astype(float)
    out["cascade_recent"] = cascade_recent.astype(float)
    out["is_green"] = is_green.astype(float)
    out["sma48"] = sma48
    out["atr96"] = atr96
    return out


def generate_signals(df, p, k, q, hold_max, s):
    ind = indicators(df, p, k, q, hold_max, s)

    close = df["close"]
    low = df["low"]

    cascade_event = ind["cascade_event"].astype(bool)
    cascade_recent_prior = (
        cascade_event.shift(1).fillna(False)
        | cascade_event.shift(2).fillna(False)
        | cascade_event.shift(3).fillna(False)
    )

    is_green = ind["is_green"].astype(bool)

    already_bounced = is_green.shift(1).fillna(False)
    first_green_after_cascade = cascade_recent_prior & is_green & (~already_bounced)

    entries = first_green_after_cascade.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    sma48 = ind["sma48"]
    atr96 = ind["atr96"]

    hold_max = int(hold_max)

    in_position = False
    entry_idx = -1
    entry_bar_low = np.nan
    stop_level = np.nan

    entries_arr = entries.values
    close_arr = close.values
    low_arr = low.values
    sma48_arr = sma48.values
    atr96_arr = atr96.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] > sma48_arr[i]
            hit_time = bars_held >= hold_max
            hit_stop = close_arr[i] < stop_level

            if hit_target or hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_low = np.nan
                stop_level = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_bar_low = low_arr[i]
            stop_level = entry_bar_low - s * atr96_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits