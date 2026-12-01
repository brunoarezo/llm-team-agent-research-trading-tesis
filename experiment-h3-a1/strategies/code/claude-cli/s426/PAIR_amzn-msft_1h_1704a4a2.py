import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_len": (20, 150, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "exit_frac": (0.1, 0.9, "float"),
    "max_hold": (4, 30, "int"),
}


def indicators(df_a, df_b, z_len, z_entry, exit_frac, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_len, min_periods=z_len).mean()
    std = log_ratio.rolling(window=z_len, min_periods=z_len).std()

    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b

    return out


def generate_signals(df_a, df_b, z_len, z_entry, exit_frac, max_hold):
    ind = indicators(df_a, df_b, z_len, z_entry, exit_frac, max_hold)

    zscore = ind["zscore"]
    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]

    valid = zscore.notna() & ret_a.notna() & ret_b.notna()

    cheap = zscore < -z_entry
    expensive = zscore > z_entry

    simultaneous_down_up = (ret_a < 0) & (ret_b > 0)
    simultaneous_up_down = (ret_a > 0) & (ret_b < 0)

    raw_entries_long = valid & cheap & simultaneous_down_up
    raw_entries_short = valid & expensive & simultaneous_up_down

    n = len(zscore)
    entries_long = pd.Series(False, index=zscore.index)
    exits_long = pd.Series(False, index=zscore.index)
    entries_short = pd.Series(False, index=zscore.index)
    exits_short = pd.Series(False, index=zscore.index)

    z_vals = zscore.values
    raw_long_vals = raw_entries_long.values
    raw_short_vals = raw_entries_short.values
    valid_vals = valid.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0
    entry_target = 0.0

    for i in range(n):
        z = z_vals[i]
        v = valid_vals[i]

        if position == 0:
            if v and raw_long_vals[i]:
                position = 1
                bars_in_pos = 0
                entry_target = -z_entry * exit_frac
                entries_long.iloc[i] = True
            elif v and raw_short_vals[i]:
                position = -1
                bars_in_pos = 0
                entry_target = z_entry * exit_frac
                entries_short.iloc[i] = True
        elif position == 1:
            bars_in_pos += 1
            do_exit = False
            if v and not np.isnan(z) and z >= entry_target:
                do_exit = True
            elif bars_in_pos >= max_hold:
                do_exit = True
            if do_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            do_exit = False
            if v and not np.isnan(z) and z <= entry_target:
                do_exit = True
            elif bars_in_pos >= max_hold:
                do_exit = True
            if do_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short