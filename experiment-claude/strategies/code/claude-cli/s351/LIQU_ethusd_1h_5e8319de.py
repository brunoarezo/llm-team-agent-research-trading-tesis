import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "drop_sigma": (0.5, 3.0, "float"),
    "hold_max": (3, 48, "int"),
    "vol_ma_mult": (0.5, 1.5, "float"),
}


def indicators(df, vol_window, drop_sigma, hold_max, vol_ma_mult):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    bar_return = (close - open_) / close

    ret_close = close.pct_change()
    rolling_std = ret_close.rolling(vol_window, min_periods=vol_window).std()

    drop_threshold = -drop_sigma * rolling_std

    bar_range = high - low
    mid_range = low + 0.5 * bar_range

    vol_ma = volume.rolling(vol_window, min_periods=vol_window).mean()
    vol_confirm_level = vol_ma * vol_ma_mult

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["rolling_std"] = rolling_std
    out["drop_threshold"] = drop_threshold
    out["mid_range"] = mid_range
    out["close"] = close
    out["volume"] = volume
    out["vol_confirm_level"] = vol_confirm_level
    return out


def generate_signals(df, vol_window, drop_sigma, hold_max, vol_ma_mult):
    ind = indicators(df, vol_window, drop_sigma, hold_max, vol_ma_mult)

    close_in_lower_half = ind["close"] < ind["mid_range"]
    sharp_drop = ind["bar_return"] < ind["drop_threshold"]
    volume_confirm = ind["volume"] > ind["vol_confirm_level"]

    entries = sharp_drop & close_in_lower_half & volume_confirm
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    mid_vals = ind["mid_range"].to_numpy()

    in_position = False
    pos_mid = np.nan
    pos_start = -1

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - pos_start
            if (close_vals[i] > pos_mid) or (bars_held >= hold_max):
                exits_arr[i] = True
                in_position = False
            continue

        if entries_arr[i]:
            in_position = True
            pos_mid = mid_vals[i]
            pos_start = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits