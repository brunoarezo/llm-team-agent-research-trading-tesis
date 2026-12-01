import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_weeks": (10, 40, "int"),
    "g": (0.5, 3.0, "float"),
    "h": (0.5, 3.0, "float"),
    "hour_exit": (9, 16, "int"),
}


def indicators(df, n_weeks, g, h, hour_exit):
    close_prev = df["close"].shift(1)
    gap = df["open"] - close_prev

    week_id = pd.Series(df.index.strftime("%G-%V"), index=df.index)
    is_week_start = week_id.ne(week_id.shift(1))

    week_start_gap = gap.where(is_week_start)
    weekly_gap_series = week_start_gap.dropna()

    min_p = max(4, n_weeks // 2)
    weekly_std = weekly_gap_series.rolling(window=n_weeks, min_periods=min_p).std().shift(1)

    gap_std = weekly_std.reindex(df.index).ffill()
    threshold = g * gap_std

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["is_week_start"] = is_week_start.astype(float)
    out["gap_std"] = gap_std
    out["threshold"] = threshold
    return out


def generate_signals(df, n_weeks, g, h, hour_exit):
    ind = indicators(df, n_weeks, g, h, hour_exit)

    gap = ind["gap"]
    is_week_start = ind["is_week_start"] > 0.5
    threshold = ind["threshold"]

    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    entries_raw = is_week_start & (gap < -threshold) & (close >= open_)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    opens_arr = open_.values
    closes_arr = close.values
    lows_arr = low.values
    dates = df.index
    entries_raw_arr = entries_raw.values
    gap_arr = gap.values

    in_position = False
    monday_open = 0.0
    friday_close = 0.0
    gap_size = 0.0
    entry_date = None

    for i in range(n):
        current_date = dates[i].date()
        current_hour = dates[i].hour

        if in_position:
            stop_level = monday_open - h * gap_size
            exit_now = False

            if lows_arr[i] <= stop_level:
                exit_now = True
            elif closes_arr[i] >= friday_close:
                exit_now = True
            elif (current_date != entry_date) or (current_hour >= hour_exit):
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False

        elif entries_raw_arr[i]:
            in_position = True
            entries.iloc[i] = True
            monday_open = opens_arr[i]
            friday_close = closes_arr[i - 1] if i - 1 >= 0 else np.nan
            gap_size = abs(gap_arr[i])
            entry_date = current_date

    return entries, exits