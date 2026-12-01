import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "vol_lookback_ratio": (2, 8, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, lookback, vol_lookback_ratio, entry_z, exit_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_ret_a = np.log(a["close"]).diff()
    log_ret_b = np.log(b["close"]).diff()

    cum_ret_a = log_ret_a.rolling(lookback, min_periods=lookback).sum()
    cum_ret_b = log_ret_b.rolling(lookback, min_periods=lookback).sum()

    mean_a = cum_ret_a.rolling(lookback, min_periods=lookback).mean()
    std_a = cum_ret_a.rolling(lookback, min_periods=lookback).std()
    mean_b = cum_ret_b.rolling(lookback, min_periods=lookback).mean()
    std_b = cum_ret_b.rolling(lookback, min_periods=lookback).std()

    z_a = (cum_ret_a - mean_a) / std_a.replace(0, np.nan)
    z_b = (cum_ret_b - mean_b) / std_b.replace(0, np.nan)

    z_spread = z_a - z_b

    short_window = max(2, lookback // vol_lookback_ratio)

    tr_a = _true_range(a)
    tr_b = _true_range(b)

    atr_a_short = tr_a.rolling(short_window, min_periods=short_window).mean()
    atr_b_short = tr_b.rolling(short_window, min_periods=short_window).mean()
    avg_range_short = (atr_a_short + atr_b_short) / 2.0

    avg_range_long_median = avg_range_short.rolling(lookback, min_periods=lookback).median()

    range_contained = avg_range_short < avg_range_long_median

    out = pd.DataFrame(index=idx)
    out["cum_ret_a"] = cum_ret_a
    out["cum_ret_b"] = cum_ret_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["z_spread"] = z_spread
    out["avg_range_short"] = avg_range_short
    out["avg_range_long_median"] = avg_range_long_median
    out["range_contained"] = range_contained
    out["entry_threshold"] = entry_z
    out["exit_threshold"] = exit_z

    return out


def generate_signals(df_a, df_b, lookback, vol_lookback_ratio, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, vol_lookback_ratio, entry_z, exit_z, hold_max)
    idx = ind.index

    z_spread = ind["z_spread"]
    range_contained = ind["range_contained"].fillna(False)

    valid = z_spread.notna() & ind["avg_range_short"].notna() & ind["avg_range_long_median"].notna()

    raw_long_entry = (z_spread < -entry_z) & range_contained & valid
    raw_short_entry = (z_spread > entry_z) & range_contained & valid
    exit_condition = (z_spread.abs() < exit_z) & z_spread.notna()

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_position = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_condition.to_numpy()

    el = np.zeros(len(idx), dtype=bool)
    xl = np.zeros(len(idx), dtype=bool)
    es = np.zeros(len(idx), dtype=bool)
    xs = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if position == 1:
            bars_in_position += 1
            if exit_arr[i] or bars_in_position >= hold_max:
                xl[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if exit_arr[i] or bars_in_position >= hold_max:
                xs[i] = True
                position = 0
                bars_in_position = 0

        if position == 0:
            if raw_long_arr[i] and not raw_short_arr[i]:
                el[i] = True
                position = 1
                bars_in_position = 0
            elif raw_short_arr[i] and not raw_long_arr[i]:
                es[i] = True
                position = -1
                bars_in_position = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short