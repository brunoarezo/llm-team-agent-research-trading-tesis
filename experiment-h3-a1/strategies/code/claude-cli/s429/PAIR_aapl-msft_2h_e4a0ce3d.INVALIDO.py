import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_entry": (0.5, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (1, 6, "int"),
}


def _session_flags(index):
    dates = pd.Series(index.date, index=index)
    is_last_of_day = dates != dates.shift(-1)
    is_last_of_day.iloc[-1] = True
    return is_last_of_day


def _compute_core(df_a, df_b, lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]
    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()
    z = (spread - mean) / std.replace(0, np.nan)
    std_pct80 = std.rolling(window=250, min_periods=lookback).quantile(0.8)
    return spread, mean, std, z, std_pct80


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    spread, mean, std, z, std_pct80 = _compute_core(df_a, df_b, lookback)
    is_last_of_day = _session_flags(df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["std_pct80"] = std_pct80
    out["is_last_of_day"] = is_last_of_day
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    spread, mean, std, z, std_pct80 = _compute_core(df_a, df_b, lookback)
    is_last_of_day = _session_flags(df_a.index)

    valid = z.notna() & std.notna() & std_pct80.notna()
    not_last_bar = ~is_last_of_day
    low_vol_regime = std < std_pct80

    entry_filter = valid & not_last_bar & low_vol_regime

    long_entry_raw = entry_filter & (z < -z_entry)
    short_entry_raw = entry_filter & (z > z_entry)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    long_raw = long_entry_raw.to_numpy()
    short_raw = short_entry_raw.to_numpy()
    last_day = is_last_of_day.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_held = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        force_exit_day_end = last_day[i]

        if position == 0:
            if long_raw[i]:
                position = 1
                bars_held = 0
                el[i] = True
            elif short_raw[i]:
                position = -1
                bars_held = 0
                es[i] = True
        elif position == 1:
            bars_held += 1
            do_exit = force_exit_day_end
            if not do_exit and not np.isnan(zi) and abs(zi) < z_exit:
                do_exit = True
            if not do_exit and bars_held >= max_hold:
                do_exit = True
            if do_exit:
                xl[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            do_exit = force_exit_day_end
            if not do_exit and not np.isnan(zi) and abs(zi) < z_exit:
                do_exit = True
            if not do_exit and bars_held >= max_hold:
                do_exit = True
            if do_exit:
                xs[i] = True
                position = 0
                bars_held = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short