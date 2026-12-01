import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (100, 600, "int"),
    "mom_bars": (2, 12, "int"),
    "entry_z": (1.2, 3.0, "float"),
    "exit_z": (0.2, 1.2, "float"),
    "stop_z": (3.0, 6.0, "float"),
}


def _spread_stats(df_a, df_b, lookback, mom_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    mean = s.rolling(window=lookback, min_periods=lookback).mean()
    std = s.rolling(window=lookback, min_periods=lookback).std()
    z = (s - mean) / std.replace(0.0, np.nan)

    mom = s - s.shift(mom_bars)

    us_session = pd.Series(s.index.hour, index=s.index).between(13, 20)

    return s, mean, std, z, mom, us_session


def indicators(df_a, df_b, lookback, mom_bars, entry_z, exit_z, stop_z):
    s, mean, std, z, mom, us_session = _spread_stats(df_a, df_b, lookback, mom_bars)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["momentum"] = mom
    out["us_session"] = us_session.astype(float)
    return out


def generate_signals(df_a, df_b, lookback, mom_bars, entry_z, exit_z, stop_z):
    s, mean, std, z, mom, us_session = _spread_stats(df_a, df_b, lookback, mom_bars)

    valid = z.notna() & mom.notna()

    cheap = valid & us_session & (z <= -entry_z) & (mom < 0)
    expensive = valid & us_session & (z >= entry_z) & (mom > 0)

    entries_long = cheap & (~expensive)
    entries_short = expensive & (~cheap)

    exit_condition = z.abs() <= exit_z
    stop_condition = z.abs() >= stop_z
    exits_common = (exit_condition | stop_condition) & z.notna()

    exits_long = exits_common
    exits_short = exits_common

    entries_long = entries_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_long = exits_long.fillna(False)
    exits_short = exits_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short