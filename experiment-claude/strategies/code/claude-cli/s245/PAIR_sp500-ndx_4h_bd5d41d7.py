import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_n": (30, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_ratio": (0.4, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback_n, z_entry, z_exit, vol_ratio, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(lookback_n, min_periods=lookback_n).mean()
    std = log_ratio.rolling(lookback_n, min_periods=lookback_n).std()
    zscore = (log_ratio - mean) / std

    ratio_ret = log_ratio.diff()

    short_win = max(int(lookback_n / 3), 2)
    vol_short = ratio_ret.rolling(short_win, min_periods=short_win).std()
    vol_long = ratio_ret.rolling(lookback_n, min_periods=lookback_n).std()

    vol_condition_ratio = vol_short / vol_long
    compression_regime = vol_condition_ratio < vol_ratio

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["vol_short"] = vol_short
    out["vol_long"] = vol_long
    out["vol_condition_ratio"] = vol_condition_ratio
    out["compression_regime"] = compression_regime

    return out


def generate_signals(df_a, df_b, lookback_n, z_entry, z_exit, vol_ratio, hold_max):
    ind = indicators(df_a, df_b, lookback_n, z_entry, z_exit, vol_ratio, hold_max)

    zscore = ind["zscore"]
    compression = ind["compression_regime"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    valid = zscore.notna() & compression.notna()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    z_vals = zscore.values
    comp_vals = compression.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_trade += 1
                if bars_in_trade >= hold_max:
                    if position == 1:
                        exits_long.iloc[i] = True
                    else:
                        exits_short.iloc[i] = True
                    position = 0
                    bars_in_trade = 0
            continue

        z = z_vals[i]
        comp = comp_vals[i]

        if position == 0:
            if comp and z < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif comp and z > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            should_exit = abs(z) < z_exit or bars_in_trade >= hold_max
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short