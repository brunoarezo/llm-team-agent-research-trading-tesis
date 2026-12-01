import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "vol_n": (10, 60, "int"),
    "d_entry": (0.5, 3.0, "float"),
    "d_exit": (0.1, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def _norm_return(df, lookback, vol_n):
    log_close = np.log(df["close"])
    ret_lb = log_close - log_close.shift(lookback)
    log_ret_1 = log_close.diff()
    vol = log_ret_1.rolling(vol_n).std()
    r_norm = ret_lb / (vol * np.sqrt(lookback))
    return r_norm


def indicators(df_a, df_b, lookback, vol_n, d_entry, d_exit, max_hold):
    r_norm_a = _norm_return(df_a, lookback, vol_n)
    r_norm_b = _norm_return(df_b, lookback, vol_n)

    idx = df_a.index.union(df_b.index)
    r_norm_a = r_norm_a.reindex(idx)
    r_norm_b = r_norm_b.reindex(idx)

    d = r_norm_a - r_norm_b

    out = pd.DataFrame(index=idx)
    out["r_norm_ni225"] = r_norm_a
    out["r_norm_gdaxi"] = r_norm_b
    out["d"] = d
    out["d_entry_upper"] = d_entry
    out["d_entry_lower"] = -d_entry
    out["d_exit"] = d_exit
    return out


def generate_signals(df_a, df_b, lookback, vol_n, d_entry, d_exit, max_hold):
    ind = indicators(df_a, df_b, lookback, vol_n, d_entry, d_exit, max_hold)
    d = ind["d"]

    valid = d.notna()

    raw_long_entry = (d < -d_entry) & valid
    raw_short_entry = (d > d_entry) & valid
    raw_exit_signal = (d.abs() < d_exit) & valid

    n = len(d)
    entries_long = pd.Series(False, index=d.index)
    exits_long = pd.Series(False, index=d.index)
    entries_short = pd.Series(False, index=d.index)
    exits_short = pd.Series(False, index=d.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    d_vals = d.values
    raw_long_entry_vals = raw_long_entry.values
    raw_short_entry_vals = raw_short_entry.values
    raw_exit_vals = raw_exit_signal.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if raw_long_entry_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if raw_exit_vals[i] or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if raw_exit_vals[i] or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short