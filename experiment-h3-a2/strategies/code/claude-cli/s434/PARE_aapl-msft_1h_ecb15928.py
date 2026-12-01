import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_bars": (20, 700, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "stop_z": (2.8, 6.5, "float"),
    "max_hold_bars": (5, 150, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def indicators(df_a, df_b, z_bars, entry_z, exit_z, stop_z, max_hold_bars):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(window=z_bars, min_periods=z_bars).mean()
    std = spread.rolling(window=z_bars, min_periods=z_bars).std()
    z = (spread - mean) / std

    day = _session_day(idx)
    is_first_bar = day.ne(day.shift(1))

    # z-score at the first bar of each session day, forward-filled through the day
    z_first = z.where(is_first_bar).ffill()
    overnight_small = z_first.abs() < entry_z

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "z": z,
            "is_first_bar": is_first_bar,
            "z_first_of_day": z_first,
            "overnight_small": overnight_small,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_bars, entry_z, exit_z, stop_z, max_hold_bars):
    ind = indicators(df_a, df_b, z_bars, entry_z, exit_z, stop_z, max_hold_bars)
    z = ind["z"]
    not_first_bar = ~ind["is_first_bar"]
    formed_intraday = ind["overnight_small"] & not_first_bar

    valid = z.notna()

    raw_long_entry = (z <= -entry_z) & formed_intraday & valid
    raw_short_entry = (z >= entry_z) & formed_intraday & valid

    exit_cond = (z.abs() <= exit_z) & valid
    stop_cond = (z.abs() >= stop_z) & valid

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_cond.to_numpy()
    stop_arr = stop_cond.to_numpy()

    out_entries_long = np.zeros(n, dtype=bool)
    out_exits_long = np.zeros(n, dtype=bool)
    out_entries_short = np.zeros(n, dtype=bool)
    out_exits_short = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_long_arr[i]:
                position = 1
                bars_in_pos = 0
                out_entries_long[i] = True
            elif raw_short_arr[i]:
                position = -1
                bars_in_pos = 0
                out_entries_short[i] = True
        else:
            bars_in_pos += 1
            should_exit = exit_arr[i] or stop_arr[i] or (bars_in_pos >= max_hold_bars)
            if should_exit:
                if position == 1:
                    out_exits_long[i] = True
                else:
                    out_exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(out_entries_long, index=z.index)
    exits_long = pd.Series(out_exits_long, index=z.index)
    entries_short = pd.Series(out_entries_short, index=z.index)
    exits_short = pd.Series(out_exits_short, index=z.index)

    return entries_long, exits_long, entries_short, exits_short