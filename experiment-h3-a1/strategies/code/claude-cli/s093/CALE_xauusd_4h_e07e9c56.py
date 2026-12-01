import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (12, 60, "int"),
    "range_quartile": (0.15, 0.45, "float"),
    "hold_bars": (2, 8, "int"),
    "thursday_hours": (12, 24, "int"),
}


def _thursday_context(df, lookback_bars, thursday_hours):
    idx = df.index
    weekday = pd.Series(idx.weekday, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_thursday = weekday == 3
    bars_per_thu = max(int(round(thursday_hours / 4)), 1)

    thu_first_open = pd.Series(np.nan, index=idx)
    thu_group_id = pd.Series(np.nan, index=idx)

    group_counter = 0
    current_group = None
    bars_in_group = 0
    open_val = np.nan

    thu_open_arr = np.full(len(idx), np.nan)
    thu_group_arr = np.full(len(idx), np.nan)

    for i in range(len(idx)):
        if is_thursday.iloc[i]:
            if current_group is None or bars_in_group >= bars_per_thu:
                group_counter += 1
                current_group = group_counter
                bars_in_group = 0
                open_val = df["open"].iloc[i]
            bars_in_group += 1
            thu_open_arr[i] = open_val
            thu_group_arr[i] = current_group
        else:
            current_group = None
            bars_in_group = 0
            open_val = np.nan

    thu_first_open = pd.Series(thu_open_arr, index=idx)
    thu_group_id = pd.Series(thu_group_arr, index=idx)

    thu_return = (df["close"] - thu_first_open) / thu_first_open

    roll_high = df["high"].rolling(lookback_bars, min_periods=lookback_bars).max()
    roll_low = df["low"].rolling(lookback_bars, min_periods=lookback_bars).min()
    roll_range = (roll_high - roll_low).replace(0, np.nan)
    close_position = (df["close"] - roll_low) / roll_range

    return thu_first_open, thu_group_id, thu_return, close_position, roll_high, roll_low


def indicators(df, lookback_bars, range_quartile, hold_bars, thursday_hours):
    thu_first_open, thu_group_id, thu_return, close_position, roll_high, roll_low = _thursday_context(
        df, lookback_bars, thursday_hours
    )

    out = pd.DataFrame(index=df.index)
    out["thu_first_open"] = thu_first_open
    out["thu_group_id"] = thu_group_id
    out["thu_return"] = thu_return
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["close_position"] = close_position
    out["range_quartile_threshold"] = range_quartile
    return out


def generate_signals(df, lookback_bars, range_quartile, hold_bars, thursday_hours):
    thu_first_open, thu_group_id, thu_return, close_position, roll_high, roll_low = _thursday_context(
        df, lookback_bars, thursday_hours
    )

    idx = df.index
    weekday = pd.Series(idx.weekday, index=idx)

    is_thursday = weekday == 3
    weak_thursday = is_thursday & (thu_return < 0) & (close_position <= range_quartile)

    entries = weak_thursday.fillna(False)

    exits = pd.Series(False, index=idx)

    n = len(idx)
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        entry_open_ref = thu_first_open.iloc[pos]
        target_exit_idx = min(pos + hold_bars, n - 1)

        exit_pos = target_exit_idx
        for j in range(pos + 1, target_exit_idx + 1):
            if df["close"].iloc[j] > entry_open_ref:
                exit_pos = j
                break

        if exit_pos >= n:
            exit_pos = n - 1

        exits.iloc[exit_pos] = True

    return entries, exits