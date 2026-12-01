import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "band": (1.0, 3.0, "float"),
    "hold_max": (4, 40, "int"),
    "mid_start": (2, 3, "int"),
    "weekend_start": (4, 5, "int"),
}


def _week_window(idx, start_day, span):
    days = idx.dayofweek
    out = np.zeros(len(days), dtype=bool)
    for k in range(span):
        out |= (days == ((start_day + k) % 7))
    return out


def indicators(df_a, df_b, lookback, band, hold_max, mid_start, weekend_start):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    s = s.reindex(df_a.index)

    mean_s = s.rolling(lookback, min_periods=lookback).mean()
    std_s = s.rolling(lookback, min_periods=lookback).std()

    upper = mean_s + band * std_s
    lower = mean_s - band * std_s

    dayofweek = pd.Series(df_a.index.dayofweek, index=df_a.index)

    mid_days_mask = pd.Series(_week_window(df_a.index, mid_start, 2), index=df_a.index)
    weekend_days_mask = pd.Series(_week_window(df_a.index, weekend_start, 4), index=df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["mean_s"] = mean_s
    out["std_s"] = std_s
    out["upper"] = upper
    out["lower"] = lower
    out["dayofweek"] = dayofweek
    out["mid_days_mask"] = mid_days_mask
    out["weekend_days_mask"] = weekend_days_mask

    return out


def generate_signals(df_a, df_b, lookback, band, hold_max, mid_start, weekend_start):
    ind = indicators(df_a, df_b, lookback, band, hold_max, mid_start, weekend_start)

    s = ind["s"]
    mean_s = ind["mean_s"]
    lower = ind["lower"]
    upper = ind["upper"]
    mid_mask = ind["mid_days_mask"]
    weekend_mask = ind["weekend_days_mask"]

    valid = mean_s.notna() & s.notna()

    raw_long_entry = valid & mid_mask & (s < lower)
    raw_short_entry = valid & weekend_mask & (s > upper)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    s_vals = s.values
    mean_vals = mean_s.values
    mid_vals = mid_mask.values
    weekend_vals = weekend_mask.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(mean_vals[i]) or np.isnan(s_vals[i]):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 1:
            bars_in_pos += 1
            cross_back = s_vals[i] >= mean_vals[i]
            left_window = not mid_vals[i]
            timeout = bars_in_pos >= hold_max
            if cross_back or left_window or timeout:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            cross_back = s_vals[i] <= mean_vals[i]
            left_window = not weekend_vals[i]
            timeout = bars_in_pos >= hold_max
            if cross_back or left_window or timeout:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_long_vals[i] and not raw_short_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i] and not raw_long_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short