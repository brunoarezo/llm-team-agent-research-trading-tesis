import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (7, 13, "int"),
    "ma_len": (20, 300, "int"),
    "pullback_bars": (1, 12, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, hora_entrada, ma_len, pullback_bars, hold_bars):
    close = df["close"]
    high = df["high"]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    hour = df.index.hour
    session_id = df.index.normalize()

    close_prev_bar = close.shift(1)
    close_pullback_ref = close.shift(1 + pullback_bars)
    high_prev_bar = high.shift(1)

    uptrend = close_prev_bar > ma.shift(1)
    pulled_back = close_prev_bar < close_pullback_ref

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_prev_bar"] = close_prev_bar
    out["close_pullback_ref"] = close_pullback_ref
    out["high_prev_bar"] = high_prev_bar
    out["uptrend"] = uptrend.astype(float)
    out["pulled_back"] = pulled_back.astype(float)
    out["hour"] = hour
    out["session_id"] = session_id.astype(np.int64)

    return out


def generate_signals(df, hora_entrada, ma_len, pullback_bars, hold_bars):
    ind = indicators(df, hora_entrada, ma_len, pullback_bars, hold_bars)

    close = df["close"]
    high = df["high"]
    n = len(df)

    hour = ind["hour"].values
    uptrend = ind["uptrend"].fillna(0).astype(bool).values
    pulled_back = ind["pulled_back"].fillna(0).astype(bool).values
    high_prev_bar = ind["high_prev_bar"].values

    entry_hour_mask = hour == hora_entrada

    entries_arr = entry_hour_mask & uptrend & pulled_back

    entries = pd.Series(entries_arr, index=df.index)

    exits_arr = np.zeros(n, dtype=bool)

    entry_idx = np.where(entries_arr)[0]
    for idx in entry_idx:
        target_exit = idx + hold_bars
        if target_exit < n:
            exits_arr[target_exit] = True
        else:
            exits_arr[n - 1] = True

        ref_high = high_prev_bar[idx]
        if not np.isnan(ref_high):
            end = min(target_exit, n - 1)
            for j in range(idx + 1, end + 1):
                if high.iloc[j] > ref_high:
                    exits_arr[j] = True
                    break

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits