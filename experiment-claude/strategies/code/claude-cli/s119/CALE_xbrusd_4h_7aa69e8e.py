import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (1, 3, "int"),
    "entry_bar_of_day": (0, 5, "int"),
    "pre_n": (2, 12, "int"),
    "hold_bars": (2, 12, "int"),
}


def _bar_of_day(df):
    # Numera las barras dentro de cada día calendario (0, 1, 2, ...)
    day = df.index.normalize()
    day_changed = day != day.to_series().shift(1).values
    day_changed = pd.Series(day_changed, index=df.index)
    group_id = day_changed.cumsum()
    bar_num = df.groupby(group_id).cumcount()
    return bar_num


def indicators(df, entry_dow, entry_bar_of_day, pre_n, hold_bars):
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    bar_of_day = _bar_of_day(df)

    pre_return = close.pct_change(periods=pre_n)
    pre_high = df["high"].rolling(window=pre_n, min_periods=pre_n).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["bar_of_day"] = bar_of_day
    out["pre_return"] = pre_return
    out["pre_high"] = pre_high
    return out


def generate_signals(df, entry_dow, entry_bar_of_day, pre_n, hold_bars):
    close = df["close"]
    ind = indicators(df, entry_dow, entry_bar_of_day, pre_n, hold_bars)

    is_entry_slot = (ind["dow"] == entry_dow) & (ind["bar_of_day"] == entry_bar_of_day)
    hedging_pressure = ind["pre_return"] < 0.0

    entries = (is_entry_slot & hedging_pressure).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    pre_high_vals = ind["pre_high"].to_numpy()
    close_vals = close.to_numpy()

    for pos in entry_positions:
        target_pos = pos + hold_bars
        stop_idx = min(target_pos, n - 1)

        threshold = pre_high_vals[pos]
        exit_pos = None
        if not np.isnan(threshold):
            for j in range(pos + 1, min(target_pos, n - 1) + 1):
                if close_vals[j] > threshold:
                    exit_pos = j
                    break

        if exit_pos is None:
            exit_pos = stop_idx

        exits.iloc[exit_pos] = True

    return entries, exits