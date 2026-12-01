import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "hold_bars": (4, 16, "int"),
    "entry_hour": (12, 20, "int"),
}


def indicators(df, ma_n, hold_bars, entry_hour):
    close = df["close"]
    open_ = df["open"]

    ma_close = close.rolling(window=ma_n, min_periods=ma_n).mean()

    idx = df.index
    weekday = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_friday = weekday == 4

    friday_group = idx.normalize().where(is_friday.values, other=pd.NaT)
    friday_open = open_.where(is_friday).groupby(friday_group).transform("first")

    friday_return = close - friday_open

    out = pd.DataFrame(index=df.index)
    out["ma_close"] = ma_close
    out["friday_open"] = friday_open
    out["friday_return"] = friday_return
    out["is_friday"] = is_friday
    out["hour"] = hour
    return out


def generate_signals(df, ma_n, hold_bars, entry_hour):
    ind = indicators(df, ma_n, hold_bars, entry_hour)
    close = df["close"]
    n = len(df)

    ma_close = ind["ma_close"]
    friday_return = ind["friday_return"]
    is_friday = ind["is_friday"]
    hour = ind["hour"]

    below_ma = close < ma_close
    weak_friday = friday_return < 0

    entry_condition = is_friday & (hour == entry_hour) & weak_friday & below_ma
    entry_condition = entry_condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entry_condition.to_numpy())

    close_vals = close.to_numpy()
    ma_vals = ma_close.to_numpy()

    in_position = False
    exit_target = -1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_set = set(entry_positions.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                entries_arr[i] = True
                in_position = True
                exit_target = i + hold_bars
        else:
            reverted = not np.isnan(ma_vals[i]) and close_vals[i] > ma_vals[i]
            time_up = i >= exit_target
            if reverted or time_up:
                exits_arr[i] = True
                in_position = False
                if i in entry_set and not entries_arr[i]:
                    entries_arr[i] = True
                    in_position = True
                    exit_target = i + hold_bars

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits