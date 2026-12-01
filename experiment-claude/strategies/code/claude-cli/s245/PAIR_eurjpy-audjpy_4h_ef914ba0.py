import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, lookback_n, z_entry, z_exit, hold_max, vol_cap):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=lookback_n, min_periods=lookback_n).mean()
    std = log_ratio.rolling(window=lookback_n, min_periods=lookback_n).std()

    zscore = (log_ratio - mean) / std

    ratio_ret = log_ratio.diff()
    realized_vol = ratio_ret.rolling(window=lookback_n, min_periods=lookback_n).std()
    long_term_median_vol = realized_vol.expanding(min_periods=lookback_n).median()

    vol_ratio = realized_vol / long_term_median_vol

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["long_term_median_vol"] = long_term_median_vol
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df_a, df_b, lookback_n, z_entry, z_exit, hold_max, vol_cap):
    ind = indicators(df_a, df_b, lookback_n, z_entry, z_exit, hold_max, vol_cap)

    zscore = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    valid = zscore.notna() & vol_ratio.notna()
    vol_ok = vol_ratio <= vol_cap

    raw_long_entry = valid & vol_ok & (zscore < -z_entry)
    raw_short_entry = valid & vol_ok & (zscore > z_entry)
    raw_exit = valid & (zscore.abs() < z_exit)

    n = len(zscore)
    entries_long = pd.Series(False, index=zscore.index)
    exits_long = pd.Series(False, index=zscore.index)
    entries_short = pd.Series(False, index=zscore.index)
    exits_short = pd.Series(False, index=zscore.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    raw_exit_arr = raw_exit.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_long_arr[i]:
                position = 1
                bars_in_pos = 1
                el[i] = True
            elif raw_short_arr[i]:
                position = -1
                bars_in_pos = 1
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if raw_exit_arr[i] or bars_in_pos > hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if raw_exit_arr[i] or bars_in_pos > hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=zscore.index)
    exits_long = pd.Series(xl, index=zscore.index)
    entries_short = pd.Series(es, index=zscore.index)
    exits_short = pd.Series(xs, index=zscore.index)

    return entries_long, exits_long, entries_short, exits_short