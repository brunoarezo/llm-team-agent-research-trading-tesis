import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (60, 400, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_stats(df_a, df_b, z_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    m = s.rolling(window=z_win, min_periods=z_win).mean()
    sd = s.rolling(window=z_win, min_periods=z_win).std()
    z = (s - m) / sd
    sd_median = sd.rolling(window=300, min_periods=300).median()
    return s, m, sd, z, sd_median


def indicators(df_a, df_b, z_win, z_entry, z_exit, z_stop, hold_max):
    s, m, sd, z, sd_median = _spread_stats(df_a, df_b, z_win)
    dispersion_ok = sd > sd_median

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["mean"] = m
    out["std"] = sd
    out["zscore"] = z
    out["std_median_300"] = sd_median
    out["dispersion_ok"] = dispersion_ok
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, z_stop, hold_max):
    s, m, sd, z, sd_median = _spread_stats(df_a, df_b, z_win)
    dispersion_ok = sd > sd_median
    valid = z.notna() & sd_median.notna()

    z = z.where(valid, np.nan)

    raw_long_entry = (z < -z_entry) & dispersion_ok & valid
    raw_short_entry = (z > z_entry) & dispersion_ok & valid

    n = len(df_a.index)
    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    raw_long_vals = raw_long_entry.to_numpy()
    raw_short_vals = raw_short_entry.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if raw_long_vals[i]:
                long_entries[i] = True
                position = 1
                bars_in_trade = 0
            elif raw_short_vals[i]:
                short_entries[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            exit_now = False
            if not np.isnan(zi):
                if abs(zi) < z_exit:
                    exit_now = True
                elif abs(zi) > z_stop:
                    exit_now = True
            if bars_in_trade >= hold_max:
                exit_now = True
            if exit_now:
                long_exits[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            exit_now = False
            if not np.isnan(zi):
                if abs(zi) < z_exit:
                    exit_now = True
                elif abs(zi) > z_stop:
                    exit_now = True
            if bars_in_trade >= hold_max:
                exit_now = True
            if exit_now:
                short_exits[i] = True
                position = 0
                bars_in_trade = 0

    idx = df_a.index
    entries_long = pd.Series(long_entries, index=idx)
    exits_long = pd.Series(long_exits, index=idx)
    entries_short = pd.Series(short_entries, index=idx)
    exits_short = pd.Series(short_exits, index=idx)

    return entries_long, exits_long, entries_short, exits_short