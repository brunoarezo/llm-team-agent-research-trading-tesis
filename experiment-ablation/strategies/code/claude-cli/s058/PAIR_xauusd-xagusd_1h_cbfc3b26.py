import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "max_bars": (10, 200, "int"),
}


def _zscore(df_a, df_b, lookback):
    log_r = np.log(df_a["close"]) - np.log(df_b["close"])
    m = log_r.rolling(window=lookback, min_periods=lookback).mean()
    s = log_r.rolling(window=lookback, min_periods=lookback).std()
    z = (log_r - m) / s
    return log_r, m, s, z


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_bars):
    log_r, m, s, z = _zscore(df_a, df_b, lookback)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_r
    out["mean"] = m
    out["std"] = s
    out["zscore"] = z
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["max_bars"] = max_bars
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_bars):
    _, _, _, z = _zscore(df_a, df_b, lookback)

    n = len(z)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            reverted = abs(zi) < z_exit
            timed_out = bars_in_pos >= max_bars

            if position == 1 and (reverted or timed_out):
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (reverted or timed_out):
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=df_a.index)
    exits_long = pd.Series(exits_long, index=df_a.index)
    entries_short = pd.Series(entries_short, index=df_a.index)
    exits_short = pd.Series(exits_short, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short