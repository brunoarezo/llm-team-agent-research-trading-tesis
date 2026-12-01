import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (10, 80, "int"),
    "z_stop": (3.0, 5.0, "float"),
}


def _spread_and_z(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index)

    mean = spread.rolling(window=lookback, min_periods=lookback).mean().shift(1)
    std = spread.rolling(window=lookback, min_periods=lookback).std().shift(1)

    z = (spread - mean) / std.replace(0.0, np.nan)

    std_median = std.rolling(window=250, min_periods=250).median().shift(1)

    return spread, mean, std, z, std_median


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold, z_stop):
    spread, mean, std, z, std_median = _spread_and_z(df_a, df_b, lookback)

    quality_ok = std > std_median

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["std_median_250"] = std_median
    out["quality_ok"] = quality_ok
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold, z_stop):
    spread, mean, std, z, std_median = _spread_and_z(df_a, df_b, lookback)
    quality_ok = (std > std_median).fillna(False)

    valid = z.notna() & quality_ok

    long_entry_raw = valid & (z <= -z_entry)
    short_entry_raw = valid & (z >= z_entry)

    long_exit_signal = (z.abs() <= z_exit) | (z >= z_stop)
    short_exit_signal = (z.abs() <= z_exit) | (z <= -z_stop)

    long_exit_signal = long_exit_signal.fillna(False)
    short_exit_signal = short_exit_signal.fillna(False)

    n = len(df_a)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    le_raw = long_entry_raw.to_numpy()
    se_raw = short_entry_raw.to_numpy()
    lex_sig = long_exit_signal.to_numpy()
    sex_sig = short_exit_signal.to_numpy()
    z_valid = valid.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if position == 1:
            bars_in_pos += 1
            force_exit = bars_in_pos >= max_hold
            if lex_sig[i] or force_exit:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            force_exit = bars_in_pos >= max_hold
            if sex_sig[i] or force_exit:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0 and z_valid[i]:
            if le_raw[i] and not se_raw[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif se_raw[i] and not le_raw[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )