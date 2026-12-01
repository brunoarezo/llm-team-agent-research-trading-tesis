import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_bars": (2, 12, "int"),
    "cutoff_hour": (9, 15, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_bars, cutoff_hour):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    hour = pd.Series(spread.index.hour, index=spread.index)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["hour"] = hour
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_bars, cutoff_hour):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_bars, cutoff_hour)
    z = ind["z"]
    hour = ind["hour"]
    idx = z.index

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    dates = pd.Series(idx.date, index=idx)

    # position state machine: 0 = flat, 1 = long spread, -1 = short spread
    position = 0
    bars_in_pos = 0
    entry_date = None

    for i in range(n):
        ts = idx[i]
        z_i = z.iloc[i]
        hour_i = hour.iloc[i]
        date_i = dates.iloc[i]

        valid = not math.isnan(z_i) if z_i is not None and not pd.isna(z_i) else False

        is_last_bar_of_day = (i == n - 1) or (dates.iloc[i + 1] != date_i)

        if position == 0:
            if valid and hour_i < cutoff_hour:
                if z_i < -z_entry:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 1
                    entry_date = date_i
                elif z_i > z_entry:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 1
                    entry_date = date_i
        else:
            bars_in_pos += 1
            force_close = is_last_bar_of_day and (date_i == entry_date)
            normalized = valid and (abs(z_i) <= z_exit)
            timed_out = bars_in_pos >= hold_bars

            should_exit = force_close or normalized or timed_out

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
                entry_date = None

    return entries_long, exits_long, entries_short, exits_short