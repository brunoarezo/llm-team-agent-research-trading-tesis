import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_bars": (3, 16, "int"),
    "exit_ma_bars": (2, 8, "int"),
    "stop_atr": (0.75, 2.0, "float"),
    "atr_bars": (12, 48, "int"),
}


def indicators(df, mom_bars, exit_ma_bars, stop_atr, atr_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    # Session open: first bar's open of each day, forward-filled across the day
    session_open = df["open"].groupby(day_series).transform("first")

    # Running max close within the day up to and including current bar
    rolling_max_close = close.rolling(window=mom_bars, min_periods=mom_bars).max()
    is_rolling_max = close >= rolling_max_close

    above_session_open = close > session_open

    # bar position within the day (0 = first bar of the day)
    bar_idx_in_day = day_series.groupby(day_series).cumcount()
    bars_per_day = day_series.groupby(day_series).transform("count")
    is_last_bar_of_day = (bar_idx_in_day + 1) >= bars_per_day

    exit_ma = close.shift(1).rolling(window=exit_ma_bars, min_periods=exit_ma_bars).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_bars, min_periods=atr_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["rolling_max_close"] = rolling_max_close
    out["is_rolling_max"] = is_rolling_max.astype(float)
    out["above_session_open"] = above_session_open.astype(float)
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    out["exit_ma"] = exit_ma
    out["atr"] = atr
    out["bar_idx_in_day"] = bar_idx_in_day.astype(float)
    return out


def generate_signals(df, mom_bars, exit_ma_bars, stop_atr, atr_bars):
    ind = indicators(df, mom_bars, exit_ma_bars, stop_atr, atr_bars)
    close = df["close"]

    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    is_last_bar_of_day = ind["is_last_bar_of_day"] > 0.5
    is_rolling_max = ind["is_rolling_max"] > 0.5
    above_session_open = ind["above_session_open"] > 0.5

    entry_condition = (~is_last_bar_of_day) & is_rolling_max & above_session_open

    exit_ma = ind["exit_ma"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    exit_ma_vals = exit_ma.values
    atr_vals = atr.values
    entry_cond_vals = entry_condition.values
    is_last_vals = is_last_bar_of_day.values
    day_vals = day_series.values

    in_position = False
    entered_today = False
    current_day = None
    max_close_since_entry = -np.inf

    for i in range(n):
        this_day = day_vals[i]
        if this_day != current_day:
            current_day = this_day
            entered_today = False
            if in_position:
                # force-close any open position at the start of a new day
                # (should not happen since we always exit on last bar, but safety net)
                exits[i - 1] = True if i > 0 else exits[i - 1]
                in_position = False
                max_close_since_entry = -np.inf

        if in_position:
            max_close_since_entry = max(max_close_since_entry, close_vals[i])

            stop_triggered = False
            if not np.isnan(atr_vals[i]):
                stop_triggered = (max_close_since_entry - close_vals[i]) > stop_atr * atr_vals[i]

            ma_triggered = False
            if not np.isnan(exit_ma_vals[i]):
                ma_triggered = close_vals[i] < exit_ma_vals[i]

            force_close = is_last_vals[i]

            if force_close or stop_triggered or ma_triggered:
                exits[i] = True
                in_position = False
                max_close_since_entry = -np.inf
        else:
            if (not entered_today) and entry_cond_vals[i] and (not is_last_vals[i]):
                entries[i] = True
                in_position = True
                entered_today = True
                max_close_since_entry = close_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s