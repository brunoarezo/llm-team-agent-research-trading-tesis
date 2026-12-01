import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 2.5, "float"),
    "V": (40, 250, "int"),
    "tp_mult": (0.1, 0.8, "float"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, k, V, tp_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    rng = high - low

    roll_std = ret.rolling(window=V, min_periods=V).std()
    roll_range_median = rng.rolling(window=V, min_periods=V).median()

    magnitude_ratio = ret.abs() / roll_std.replace(0, np.nan)
    range_ratio = rng / roll_range_median.replace(0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index, dtype=float)
    dow = pd.Series(df.index.dayofweek, index=df.index, dtype=float)

    out = pd.DataFrame(
        {
            "ret": ret,
            "range": rng,
            "roll_std": roll_std,
            "roll_range_median": roll_range_median,
            "magnitude_ratio": magnitude_ratio,
            "range_ratio": range_ratio,
            "hour": hour,
            "dayofweek": dow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, V, tp_mult, hold_bars):
    ind = indicators(df, k, V, tp_mult, hold_bars)

    ret = ind["ret"]
    roll_std = ind["roll_std"]
    range_ratio = ind["range_ratio"]
    hour = ind["hour"]
    dow = ind["dayofweek"]

    # Todo lo referido a la "barra previa" se alinea a la barra actual mediante
    # shift(1): en la barra i solo se usa información ya cerrada de la barra i-1.
    prev_ret = ret.shift(1)
    prev_roll_std = roll_std.shift(1)
    prev_range_ratio = range_ratio.shift(1)
    prev_hour = hour.shift(1)
    prev_dow = dow.shift(1)

    window_ok = (prev_dow == 4) & (prev_hour >= 16) & (prev_hour <= 19)
    direction_ok = prev_ret < 0
    magnitude_ok = (prev_roll_std > 0) & (prev_ret.abs() > k * prev_roll_std)
    range_ok = prev_range_ratio > 1.0

    raw_entry = (window_ok & direction_ok & magnitude_ok & range_ok).fillna(False)

    n = len(df)
    open_vals = df["open"].values
    high_vals = df["high"].values
    dow_vals = dow.values
    hour_vals = hour.values
    prev_roll_std_vals = prev_roll_std.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_open = np.nan
    entry_std = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_open = open_vals[i]
                std_val = prev_roll_std_vals[i]
                entry_std = std_val if not np.isnan(std_val) else 0.0
        else:
            bars_held = i - entry_idx
            is_friday = dow_vals[i] == 4
            is_last_bar_of_week = is_friday and (
                i == n - 1 or dow_vals[i + 1] != 4
            )
            target = entry_open + tp_mult * entry_std
            recovered = high_vals[i] >= target
            timed_out = bars_held >= hold_bars

            if is_last_bar_of_week or recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_open = np.nan
                entry_std = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits