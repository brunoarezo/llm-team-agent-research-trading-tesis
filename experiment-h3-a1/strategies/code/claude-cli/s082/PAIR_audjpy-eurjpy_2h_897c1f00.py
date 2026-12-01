import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_bars": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_bars": (5, 100, "int"),
}


def _zscore(df_a, df_b, lookback_bars):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    mean = log_ratio.rolling(lookback_bars).mean()
    std = log_ratio.rolling(lookback_bars).std()
    z = (log_ratio - mean) / std
    return log_ratio, mean, std, z


def indicators(df_a, df_b, lookback_bars, z_entry, z_exit, hold_bars):
    log_ratio, mean, std, z = _zscore(df_a, df_b, lookback_bars)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    out["ratio_diff"] = log_ratio.diff()
    return out


def generate_signals(df_a, df_b, lookback_bars, z_entry, z_exit, hold_bars):
    log_ratio, mean, std, z = _zscore(df_a, df_b, lookback_bars)

    ratio_rising = log_ratio >= log_ratio.shift(1)
    ratio_falling = log_ratio <= log_ratio.shift(1)

    raw_long_entry = (z < -z_entry) & ratio_rising
    raw_short_entry = (z > z_entry) & ratio_falling

    valid = z.notna() & log_ratio.shift(1).notna()
    raw_long_entry = raw_long_entry & valid
    raw_short_entry = raw_short_entry & valid

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        if position == 0:
            if not np.isnan(zi):
                if raw_long_vals[i]:
                    position = 1
                    bars_in_pos = 0
                    el[i] = True
                elif raw_short_vals[i]:
                    position = -1
                    bars_in_pos = 0
                    es[i] = True
        elif position == 1:
            bars_in_pos += 1
            should_exit = False
            if not np.isnan(zi) and zi >= -z_exit:
                should_exit = True
            elif bars_in_pos >= hold_bars:
                should_exit = True
            if should_exit:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            should_exit = False
            if not np.isnan(zi) and zi <= z_exit:
                should_exit = True
            elif bars_in_pos >= hold_bars:
                should_exit = True
            if should_exit:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short