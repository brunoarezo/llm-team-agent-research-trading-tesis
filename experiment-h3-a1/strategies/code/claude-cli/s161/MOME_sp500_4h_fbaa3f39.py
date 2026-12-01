import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_win": (10, 60, "int"),
    "p_in": (0.55, 0.80, "float"),
    "p_out": (0.35, 0.55, "float"),
    "vol_win": (10, 40, "int"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, mom_win, p_in, p_out, vol_win, hold_max):
    close = df["close"]
    up_bar = (close > close.shift(1)).astype(float)

    p = up_bar.rolling(mom_win).mean()

    cum_ret = close / close.shift(mom_win) - 1.0

    ret = close.pct_change()
    vol = ret.rolling(vol_win).std()
    vol_median_250 = vol.rolling(250, min_periods=vol_win).median()

    out = pd.DataFrame(index=df.index)
    out["p"] = p
    out["cum_ret"] = cum_ret
    out["vol"] = vol
    out["vol_median_250"] = vol_median_250
    return out


def generate_signals(df, mom_win, p_in, p_out, vol_win, hold_max):
    ind = indicators(df, mom_win, p_in, p_out, vol_win, hold_max)
    p = ind["p"]
    cum_ret = ind["cum_ret"]
    vol = ind["vol"]
    vol_median_250 = ind["vol_median_250"]

    entry_cond = (p > p_in) & (cum_ret > 0) & (vol < vol_median_250)
    exit_signal_cond = (p < p_out) | (cum_ret < 0)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_vals = entry_cond.fillna(False).to_numpy()
    exit_vals = exit_signal_cond.fillna(False).to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits