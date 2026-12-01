import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 300, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (10, 120, "int"),
}


def _zscore(df_a, df_b, lookback):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    mean = log_ratio.rolling(lookback).mean().shift(1)
    std = log_ratio.rolling(lookback).std().shift(1)
    z = (log_ratio - mean) / std.replace(0, np.nan)
    return log_ratio, mean, std, z


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    log_ratio, mean, std, z = _zscore(df_a, df_b, lookback)

    std_rank = std.rolling(500, min_periods=50).apply(
        lambda x: (pd.Series(x).rank(pct=True).iloc[-1]), raw=False
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    out["std_pct_rank"] = std_rank
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    log_ratio, mean, std, z = _zscore(df_a, df_b, lookback)

    std_rank = std.rolling(500, min_periods=50).apply(
        lambda x: (pd.Series(x).rank(pct=True).iloc[-1]), raw=False
    )

    low_vol_decile = std_rank <= 0.10

    valid = z.notna() & std.notna() & (~low_vol_decile)

    entries_long = valid & (z <= -z_entry)
    entries_short = valid & (z >= z_entry)

    exit_signal = z.abs() <= z_exit

    n = len(df_a)
    entries_long_arr = entries_long.to_numpy()
    entries_short_arr = entries_short.to_numpy()
    exit_arr = exit_signal.fillna(False).to_numpy()

    exits_long = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)
    out_entries_long = np.zeros(n, dtype=bool)
    out_entries_short = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    for i in range(n):
        if position == 0:
            if entries_long_arr[i]:
                position = 1
                bars_in_trade = 0
                out_entries_long[i] = True
            elif entries_short_arr[i]:
                position = -1
                bars_in_trade = 0
                out_entries_short[i] = True
        else:
            bars_in_trade += 1
            should_exit = exit_arr[i] or (bars_in_trade >= max_hold)
            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_trade = 0

    entries_long_s = pd.Series(out_entries_long, index=df_a.index)
    exits_long_s = pd.Series(exits_long, index=df_a.index)
    entries_short_s = pd.Series(out_entries_short, index=df_a.index)
    exits_short_s = pd.Series(exits_short, index=df_a.index)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s