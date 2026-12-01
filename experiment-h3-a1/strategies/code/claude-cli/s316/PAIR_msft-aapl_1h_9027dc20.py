import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "max_hold": (4, 60, "int"),
    "vol_lookback_mult": (10, 30, "int"),
}


def _session_end_mask(index):
    idx = pd.Series(index, index=index)
    day = idx.index.normalize()
    next_day = idx.groupby(day).transform("last")
    is_last_of_day = idx.index == next_day.index.map(lambda x: x)
    return is_last_of_day


def _compute_core(df_a, df_b, lookback, vol_lookback_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    mean_r = r.rolling(window=lookback, min_periods=lookback).mean()
    std_r = r.rolling(window=lookback, min_periods=lookback).std()

    mean_r_prev = mean_r.shift(1)
    std_r_prev = std_r.shift(1)

    z = (r - mean_r_prev) / std_r_prev

    vol_window = lookback * vol_lookback_mult
    std_median = std_r_prev.rolling(window=vol_window, min_periods=vol_window).median()

    return r, mean_r_prev, std_r_prev, z, std_median


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold, vol_lookback_mult):
    r, mean_r_prev, std_r_prev, z, std_median = _compute_core(
        df_a, df_b, lookback, vol_lookback_mult
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["mean_r"] = mean_r_prev
    out["std_r"] = std_r_prev
    out["z"] = z
    out["std_median"] = std_median
    out["vol_ok"] = std_r_prev > std_median

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold, vol_lookback_mult):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold, vol_lookback_mult)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(df_a.index)
    idx = df_a.index

    day = idx.normalize()
    day_series = pd.Series(day, index=idx)
    is_last_bar_of_day = day_series != day_series.shift(-1)
    weekday = pd.Series(idx.weekday, index=idx)
    is_friday_last_bar = is_last_bar_of_day & (weekday == 4)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values
    vol_ok_vals = vol_ok.values
    friday_close_vals = is_friday_last_bar.values

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        if position == 0:
            if valid and vol_ok_vals[i]:
                if zi < -entry_z:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > entry_z:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_close = False

            if valid and abs(zi) < exit_z:
                should_close = True
            elif bars_in_pos >= max_hold:
                should_close = True
            elif friday_close_vals[i]:
                should_close = True

            if should_close:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short