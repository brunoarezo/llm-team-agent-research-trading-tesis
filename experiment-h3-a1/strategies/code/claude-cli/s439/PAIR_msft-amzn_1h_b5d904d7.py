import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (10, 60, "int"),
}


def _compute_core(df_a, df_b, lookback):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    mean = s.rolling(window=lookback, min_periods=lookback).mean()
    std = s.rolling(window=lookback, min_periods=lookback).std()
    z = (s - mean) / std
    z = z.where(std > 0)

    session_date = pd.Series(common_idx.date, index=common_idx)
    is_first_bar = session_date != session_date.shift(1)

    out = pd.DataFrame(
        {
            "spread": s,
            "mean": mean,
            "std": std,
            "z": z,
            "is_first_bar": is_first_bar,
        },
        index=common_idx,
    )
    return out


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    core = _compute_core(df_a, df_b, lookback)
    return core[["spread", "mean", "std", "z"]]


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    core = _compute_core(df_a, df_b, lookback)
    idx = core.index
    z = core["z"]
    std = core["std"]
    is_first_bar = core["is_first_bar"]

    valid = std.notna() & (std > 0) & z.notna() & (~is_first_bar)

    raw_long_entry = valid & (z <= -z_entry)
    raw_short_entry = valid & (z >= z_entry)
    raw_exit = z.notna() & (z.abs() <= z_exit)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    raw_long_entry_vals = raw_long_entry.values
    raw_short_entry_vals = raw_short_entry.values
    raw_exit_vals = raw_exit.values

    for i in range(len(idx)):
        le = False
        xl = False
        se = False
        xs = False

        if position == 1:
            bars_in_pos += 1
            if raw_exit_vals[i] or bars_in_pos >= max_hold:
                xl = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if raw_exit_vals[i] or bars_in_pos >= max_hold:
                xs = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_long_entry_vals[i]:
                le = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry_vals[i]:
                se = True
                position = -1
                bars_in_pos = 0

        entries_long.iloc[i] = le
        exits_long.iloc[i] = xl
        entries_short.iloc[i] = se
        exits_short.iloc[i] = xs

    return entries_long, exits_long, entries_short, exits_short