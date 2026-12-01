import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "trend_ma": (20, 300, "int"),
    "hold_bars": (2, 24, "int"),
    "stop_bars": (3, 30, "int"),
}


def indicators(df, entry_dow, trend_ma, hold_bars, stop_bars):
    close = df["close"]

    sma = close.rolling(trend_ma, min_periods=trend_ma).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)
    rolling_min_close = close.shift(1).rolling(stop_bars, min_periods=stop_bars).min()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["dow"] = dow
    out["rolling_min_close"] = rolling_min_close
    out["above_trend"] = (close > sma).astype(float)
    return out


def generate_signals(df, entry_dow, trend_ma, hold_bars, stop_bars):
    close = df["close"]
    n = len(df)

    sma = close.rolling(trend_ma, min_periods=trend_ma).mean()
    dow = pd.Series(df.index.dayofweek, index=df.index)
    rolling_min_close = close.shift(1).rolling(stop_bars, min_periods=stop_bars).min()

    entries = (dow == entry_dow) & (close > sma)
    entries = entries.fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    stop_level_arr = rolling_min_close.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            stop_triggered = not np.isnan(stop_level_arr[i]) and close_arr[i] < stop_level_arr[i]
            time_triggered = bars_since_entry >= hold_bars
            if stop_triggered or time_triggered:
                exits[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits_series = pd.Series(exits, index=df.index)

    return entries, exits_series