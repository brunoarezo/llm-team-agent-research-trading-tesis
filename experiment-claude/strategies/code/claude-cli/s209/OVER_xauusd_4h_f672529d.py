import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "median_window": (50, 150, "int"),
    "entry_hour": (12, 20, "int"),
    "hold_bars": (1, 10, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, atr_n, median_window, entry_hour, hold_bars, stop_atr):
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

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median_ref = atr.rolling(median_window, min_periods=median_window).median()

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    contained_range = (atr < atr_median_ref).astype(float)
    is_friday_entry_hour = ((dow == 4) & (hour == entry_hour)).astype(float)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_median_ref": atr_median_ref,
            "dayofweek": dow,
            "hour": hour,
            "contained_range": contained_range,
            "is_friday_entry_hour": is_friday_entry_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, median_window, entry_hour, hold_bars, stop_atr):
    ind = indicators(df, atr_n, median_window, entry_hour, hold_bars, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_condition = (
        (ind["dayofweek"] == 4)
        & (ind["hour"] == entry_hour)
        & (ind["atr"] < ind["atr_median_ref"])
    )

    close = df["close"]
    low = df["low"]
    atr = ind["atr"]

    entry_positions = np.flatnonzero(raw_entry_condition.to_numpy())

    exit_pos = -1
    for pos in entry_positions:
        if pos <= exit_pos:
            continue

        entry_price = close.iloc[pos]
        entry_atr = atr.iloc[pos]
        if pd.isna(entry_atr):
            continue

        stop_level = entry_price - stop_atr * entry_atr
        target_exit = min(pos + hold_bars, n - 1)
        actual_exit = target_exit

        for j in range(pos + 1, target_exit + 1):
            if low.iloc[j] <= stop_level:
                actual_exit = j
                break

        entries.iloc[pos] = True
        exits.iloc[actual_exit] = True
        exit_pos = actual_exit

    return entries, exits