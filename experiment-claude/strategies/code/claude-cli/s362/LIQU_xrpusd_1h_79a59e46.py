import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "k": (0.5, 3.0, "float"),
    "range_pos": (0.2, 0.5, "float"),
    "act_mult": (1.2, 3.0, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, vol_window, k, range_pos, act_mult, hold_max):
    eps = 1e-12

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret1 = close.pct_change()
    ret_std = ret1.rolling(window=vol_window, min_periods=vol_window).std()

    close_lag2 = close.shift(2)
    ret2 = close / close_lag2 - 1.0

    thresh = -k * ret_std

    bar_range = high - low
    close_pos = (close - low) / (bar_range + eps)

    vol_mean = volume.rolling(window=vol_window, min_periods=vol_window).mean()
    act_ratio = volume / (vol_mean + eps)

    two_down = (close < close.shift(1)) & (close.shift(1) < close.shift(2))

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["ret_std"] = ret_std
    out["ret2"] = ret2
    out["thresh"] = thresh
    out["close_pos"] = close_pos
    out["act_ratio"] = act_ratio
    out["two_down"] = two_down.astype(float)
    out["close_lag2"] = close_lag2

    return out


def generate_signals(df, vol_window, k, range_pos, act_mult, hold_max):
    ind = indicators(df, vol_window, k, range_pos, act_mult, hold_max)

    two_down = ind["two_down"] == 1.0
    ret2_cond = ind["ret2"] < ind["thresh"]
    close_pos_cond = ind["close_pos"] < range_pos
    act_cond = ind["act_ratio"] > act_mult

    setup = two_down & ret2_cond & close_pos_cond & act_cond
    setup = setup.fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    close_lag2 = ind["close_lag2"].to_numpy()
    setup_arr = setup.to_numpy()

    in_position = False
    entry_idx = -1
    target_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False
            if not np.isnan(target_level) and close[i] > target_level:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                continue

        if not in_position and i > 0 and setup_arr[i - 1]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            target_level = close_lag2[i - 1]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits