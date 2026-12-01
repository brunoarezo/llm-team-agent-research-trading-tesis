import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (5, 30, "int"),
    "atr_period": (5, 30, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "hold_bars": (2, 16, "int"),
    "entry_hour": (0, 23, "int"),
}


def indicators(df, ma_period, atr_period, stop_atr, hold_bars, entry_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    is_entry_hour = (hour == entry_hour).astype(int)
    close_above_ma = close - ma
    stop_ref = low - stop_atr * atr

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "close_above_ma": close_above_ma,
            "is_entry_hour": is_entry_hour,
            "stop_ref": stop_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_period, atr_period, stop_atr, hold_bars, entry_hour):
    ind = indicators(df, ma_period, atr_period, stop_atr, hold_bars, entry_hour)

    close = df["close"].values
    low = df["low"].values
    ma = ind["ma"].values
    atr = ind["atr"].values
    hour = df.index.hour

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    stop_level = -np.inf
    entered_today = False
    current_day = None

    for i in range(n):
        day = df.index[i].date()
        if day != current_day:
            current_day = day
            entered_today = False

        if in_position:
            bars_held += 1
            hit_stop = close[i] < stop_level
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                stop_level = -np.inf
        else:
            if (
                not entered_today
                and hour[i] == entry_hour
                and not np.isnan(ma[i])
                and not np.isnan(atr[i])
                and close[i] > ma[i]
            ):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                stop_level = low[i] - stop_atr * atr[i]
                entered_today = True

    return entries, exits