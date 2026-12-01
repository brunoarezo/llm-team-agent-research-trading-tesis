import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (10, 20, "int"),
    "signal_bars": (1, 5, "int"),
    "min_move_atr": (0.1, 1.0, "float"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr14(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    return atr


def indicators(df, entry_hour, signal_bars, min_move_atr, hold_bars, stop_atr):
    close = df["close"]
    atr = _atr14(df)

    cum_return = close - close.shift(signal_bars)
    move_threshold = min_move_atr * atr

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr
    out["cum_return"] = cum_return
    out["move_threshold"] = move_threshold
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["day"] = df.index.normalize()
    return out


def generate_signals(df, entry_hour, signal_bars, min_move_atr, hold_bars, stop_atr):
    close = df["close"]
    ind = indicators(df, entry_hour, signal_bars, min_move_atr, hold_bars, stop_atr)

    atr = ind["atr14"]
    cum_return = ind["cum_return"]
    move_threshold = ind["move_threshold"]
    is_entry_hour = ind["is_entry_hour"] > 0.5
    day = ind["day"]

    valid = atr.notna() & cum_return.notna()
    entry_condition = (
        is_entry_hour
        & valid
        & (cum_return > 0)
        & (cum_return > move_threshold)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Precompute day boundaries: last bar index of each trading day.
    day_values = day.values
    last_bar_of_day = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if day_values[i] != day_values[i + 1]:
            last_bar_of_day[i] = True
    if n > 0:
        last_bar_of_day[n - 1] = True

    entry_idx_list = np.where(entry_condition.values)[0]

    atr_values = atr.values
    close_values = close.values
    low_values = df["low"].values

    in_position = False
    position_exit_i = -1
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            # Check stop first: if low breaches stop level, exit this bar.
            if low_values[i] <= stop_level:
                exits.iloc[i] = True
                in_position = False
            elif i >= position_exit_i or last_bar_of_day[i]:
                exits.iloc[i] = True
                in_position = False
            continue

        if entry_condition.iloc[i] and not np.isnan(atr_values[i]):
            entries.iloc[i] = True
            in_position = True
            stop_level = close_values[i] - stop_atr * atr_values[i]
            position_exit_i = i + hold_bars
            # If the hold period or even entry bar is last bar of day, exit same bar handled next loop.
            if last_bar_of_day[i]:
                exits.iloc[i] = True
                in_position = False

    return entries, exits