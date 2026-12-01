import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "k_range": (1.5, 4.0, "float"),
    "k_vol": (1.2, 3.5, "float"),
    "stop_k": (0.5, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, k_range, k_vol, stop_k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    vol_avg = volume.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = (high - low)
    range_ratio = bar_range / atr
    vol_ratio = volume / vol_avg

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    bar_return = close - prev_close

    mid_point = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["volume_avg"] = vol_avg
    out["range_ratio"] = range_ratio
    out["volume_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["bar_return"] = bar_return
    out["mid_point"] = mid_point
    return out


def generate_signals(df, atr_n, k_range, k_vol, stop_k, hold_max):
    ind = indicators(df, atr_n, k_range, k_vol, stop_k, hold_max)

    close = df["close"]
    low = df["low"]

    cond_range = ind["range_ratio"] > k_range
    cond_vol = ind["volume_ratio"] > k_vol
    cond_close_pos = ind["close_pos"] <= (1.0 / 3.0)
    cond_neg_return = ind["bar_return"] < 0

    entries_raw = cond_range & cond_vol & cond_close_pos & cond_neg_return
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_mid = np.nan
    entry_low = np.nan
    entry_atr = np.nan

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    mid_arr = ind["mid_point"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_mid = mid_arr[i]
                entry_low = low_arr[i]
                entry_atr = atr_arr[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            exit_signal = False

            if not np.isnan(entry_mid) and close_arr[i] > entry_mid:
                exit_signal = True

            if bars_held >= hold_max:
                exit_signal = True

            if not np.isnan(entry_atr) and not np.isnan(entry_low):
                stop_level = entry_low - stop_k * entry_atr
                if close_arr[i] < stop_level:
                    exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_mid = np.nan
                entry_low = np.nan
                entry_atr = np.nan

    return entries, exits