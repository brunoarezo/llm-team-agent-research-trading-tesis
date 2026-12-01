import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "entry_z": (1.5, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_cap):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    std = log_ratio.rolling(window=lookback, min_periods=lookback).std()

    z_score = (log_ratio - mean) / std.replace(0.0, np.nan)

    ratio_ret = log_ratio.diff()
    realized_vol = ratio_ret.rolling(window=lookback, min_periods=lookback).std()
    vol_median_250 = realized_vol.rolling(window=250, min_periods=lookback).median()
    vol_ratio = realized_vol / vol_median_250.replace(0.0, np.nan)

    vol_ok = vol_ratio <= vol_cap

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z_score"] = z_score
    out["realized_vol"] = realized_vol
    out["vol_median_250"] = vol_median_250
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_cap):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_cap)
    z = ind["z_score"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(df_a)
    index = df_a.index

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    z_vals = z.values
    vol_ok_vals = vol_ok.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not math.isnan(zi) if zi is not None else False
        try:
            valid = valid and not np.isnan(zi)
        except TypeError:
            valid = False

        if position == 0:
            if valid and vol_ok_vals[i]:
                if zi <= -entry_z:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_trade = 0
                elif zi >= entry_z:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            force_exit = False
            normal_exit = False

            if valid:
                if position == 1:
                    if zi <= -3.5:
                        force_exit = True
                    elif zi >= -exit_z:
                        normal_exit = True
                elif position == -1:
                    if zi >= 3.5:
                        force_exit = True
                    elif zi <= exit_z:
                        normal_exit = True

            timed_exit = bars_in_trade >= hold_max

            if force_exit or normal_exit or timed_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                elif position == -1:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short