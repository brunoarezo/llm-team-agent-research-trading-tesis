import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "hold_bars": (1, 6, "int"),
    "lookback": (10, 80, "int"),
    "band": (0.3, 2.5, "float"),
    "weekday_max": (0, 4, "int"),
}


def _log_spread(df_a, df_b):
    return np.log(df_a["close"]) + np.log(df_b["close"])


def indicators(df_a, df_b, entry_hour, hold_bars, lookback, band, weekday_max):
    spread = _log_spread(df_a, df_b)
    mean = spread.rolling(lookback, min_periods=lookback).mean()
    std = spread.rolling(lookback, min_periods=lookback).std()

    idx = spread.index
    hours = pd.Series(idx.hour, index=idx)
    weekdays = pd.Series(idx.weekday, index=idx)

    is_window = (hours == entry_hour) & (weekdays <= weekday_max)
    upper_band = mean + band * std

    out = pd.DataFrame({
        "spread": spread,
        "mean": mean,
        "std": std,
        "upper_band": upper_band,
        "is_window": is_window,
        "below_mean": spread < mean,
    }, index=idx)
    return out


def generate_signals(df_a, df_b, entry_hour, hold_bars, lookback, band, weekday_max):
    ind = indicators(df_a, df_b, entry_hour, hold_bars, lookback, band, weekday_max)
    idx = ind.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = ind["mean"].notna() & ind["std"].notna()
    entry_cond = (
        ind["is_window"]
        & valid
        & ind["below_mean"]
    )

    in_position = False
    entry_pos = -1
    last_entry_day = None

    spread = ind["spread"].values
    upper_band = ind["upper_band"].values
    cond_arr = entry_cond.values
    day_arr = pd.Series(idx.date, index=idx).values

    for i in range(n):
        if in_position:
            bars_held = i - entry_pos
            breached = (not np.isnan(upper_band[i])) and (spread[i] > upper_band[i])
            timed_out = bars_held >= hold_bars
            if breached or timed_out:
                exits_long[idx[i]] = True
                in_position = False
            continue

        if cond_arr[i]:
            today = day_arr[i]
            if last_entry_day is not None and today == last_entry_day:
                continue
            entries_long[idx[i]] = True
            in_position = True
            entry_pos = i
            last_entry_day = today

    return entries_long, exits_long, entries_short, exits_short