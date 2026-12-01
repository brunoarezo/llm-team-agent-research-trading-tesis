import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (30, 150, "int"),
    "ret_q": (0.02, 0.20, "float"),
    "vol_q": (0.80, 0.98, "float"),
    "close_pos_max": (0.20, 0.45, "float"),
    "hold_max": (6, 48, "int"),
}


def indicators(df, lookback, ret_q, vol_q, close_pos_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    ret = close.pct_change()

    ret_thresh = ret.rolling(lookback, min_periods=lookback).quantile(ret_q)
    vol_thresh = volume.rolling(lookback, min_periods=lookback).quantile(vol_q)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    is_crash = (ret < ret_thresh) & (volume > vol_thresh) & (close_pos < close_pos_max)

    bullish_bar = close > open_

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_thresh"] = ret_thresh
    out["vol_thresh"] = vol_thresh
    out["close_pos"] = close_pos
    out["is_crash"] = is_crash.astype(float)
    out["bullish_bar"] = bullish_bar.astype(float)
    return out


def generate_signals(df, lookback, ret_q, vol_q, close_pos_max, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    ret = close.pct_change()
    ret_thresh = ret.rolling(lookback, min_periods=lookback).quantile(ret_q)
    vol_thresh = volume.rolling(lookback, min_periods=lookback).quantile(vol_q)
    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    is_crash = (ret < ret_thresh) & (volume > vol_thresh) & (close_pos < close_pos_max)
    bullish_bar = close > open_

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.values
    open_arr = open_.values
    low_arr = low.values
    is_crash_arr = is_crash.values
    bullish_arr = bullish_bar.values

    in_position = False
    entry_idx = -1
    pending_event_idx = -1  # index of last unconfirmed crash bar (event bar)
    ref_close_prev_event = np.nan  # close of bar before event (target to reclaim)
    event_low = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_arr[i] > ref_close_prev_event:
                exits.iloc[i] = True
                in_position = False
                pending_event_idx = -1
            elif close_arr[i] < event_low:
                exits.iloc[i] = True
                in_position = False
                pending_event_idx = -1
            elif bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                pending_event_idx = -1
            continue

        if pending_event_idx == -1:
            if is_crash_arr[i] and i > 0:
                pending_event_idx = i
                event_low = low_arr[i]
                ref_close_prev_event = close_arr[i - 1]
        else:
            # waiting for confirmation bullish bar after the event
            if bullish_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
            else:
                # if a new, more recent crash occurs, refresh the event reference
                if is_crash_arr[i] and i > 0:
                    pending_event_idx = i
                    event_low = low_arr[i]
                    ref_close_prev_event = close_arr[i - 1]
                # else keep waiting

    return entries, exits