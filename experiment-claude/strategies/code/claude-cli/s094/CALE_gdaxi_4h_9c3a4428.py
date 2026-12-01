import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_dow": (1, 3, "int"),
    "prev_n": (2, 12, "int"),
    "hold_bars": (4, 20, "int"),
    "stop_n": (3, 20, "int"),
}


def indicators(df, entry_dow, prev_n, hold_bars, stop_n):
    close = df["close"]
    low = df["low"]

    is_first_bar_of_day = df.index.to_series().dt.date.ne(
        df.index.to_series().dt.date.shift(1)
    )
    dow_match = (df.index.dayofweek == entry_dow) & is_first_bar_of_day.values

    prev_return = close.pct_change(periods=prev_n)
    stop_level = low.shift(1).rolling(window=stop_n, min_periods=stop_n).min()

    out = pd.DataFrame(index=df.index)
    out["dow_match"] = dow_match.astype(float)
    out["prev_return"] = prev_return
    out["stop_level"] = stop_level
    return out


def generate_signals(df, entry_dow, prev_n, hold_bars, stop_n):
    close = df["close"]

    ind = indicators(df, entry_dow, prev_n, hold_bars, stop_n)
    dow_match = ind["dow_match"] > 0.5
    prev_return = ind["prev_return"]
    stop_level = ind["stop_level"]

    setup = dow_match & (prev_return < 0) & prev_return.notna() & stop_level.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = close.values
    stop_vals = stop_level.values
    setup_vals = setup.values

    in_position = False
    bars_since_entry = 0
    entry_stop = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_stop = close_vals[i] < entry_stop
            time_exit = bars_since_entry >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_stop = np.nan
                bars_since_entry = 0
            continue

        if setup_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_since_entry = 0
            entry_stop = stop_vals[i]

    return entries, exits