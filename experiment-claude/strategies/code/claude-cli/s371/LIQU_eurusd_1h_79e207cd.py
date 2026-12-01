import pandas as pd
import numpy as np

PARAM_SPACE = {
    "norm_len": (10, 60, "int"),
    "tick_mult": (0.3, 0.9, "float"),
    "move_mult": (0.5, 2.5, "float"),
    "look_len": (5, 40, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, norm_len, tick_mult, move_mult, look_len, hold_max):
    close = df["close"]
    volume = df["volume"]
    low = df["low"]

    ret = close.pct_change()

    vol_avg = volume.rolling(norm_len, min_periods=norm_len).mean()
    vol_ratio = volume / vol_avg

    ret_std = ret.rolling(norm_len, min_periods=norm_len).std()

    low_min = low.rolling(look_len, min_periods=look_len).min()
    dist_to_min = close - low_min

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["ret_std"] = ret_std
    out["low_min_lookback"] = low_min
    out["dist_to_min"] = dist_to_min
    out["illiquid_flag"] = vol_ratio < tick_mult
    out["move_flag"] = ret < -move_mult * ret_std
    out["not_breakdown_flag"] = close > low_min

    return out


def generate_signals(df, norm_len, tick_mult, move_mult, look_len, hold_max):
    ind = indicators(df, norm_len, tick_mult, move_mult, look_len, hold_max)

    entry_condition = (
        ind["illiquid_flag"]
        & ind["move_flag"]
        & ind["not_breakdown_flag"]
    )

    valid = (
        ind["vol_avg"].notna()
        & ind["ret_std"].notna()
        & ind["low_min_lookback"].notna()
    )

    entry_signal = entry_condition & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    vol_ratio_arr = ind["vol_ratio"].to_numpy()
    entry_signal_arr = entry_signal.to_numpy()

    in_position = False
    entry_idx = -1
    entry_open_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                in_position = True
                entry_idx = i
                entry_open_level = open_arr[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            recovered = close_arr[i] >= entry_open_level
            flow_back_no_recover = (vol_ratio_arr[i] >= 1.0) and (not recovered)
            forced_close = bars_held >= hold_max

            if recovered or flow_back_no_recover or forced_close:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_open_level = np.nan

    return entries, exits