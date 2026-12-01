import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow": (0, 4, "int"),
    "n_trend": (15, 120, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, dow, n_trend, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    weekday = pd.Series(df.index.weekday, index=df.index)
    date_only = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = (date_only != date_only.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr14"] = atr14
    out["weekday"] = weekday.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day
    out["trend_ok"] = (close > sma_trend).astype(float)
    return out


def generate_signals(df, dow, n_trend, hold_bars, stop_atr):
    ind = indicators(df, dow, n_trend, hold_bars, stop_atr)
    close = df["close"]

    weekday = pd.Series(df.index.weekday, index=df.index)
    date_only = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = date_only != date_only.shift(1)

    entry_condition = (
        is_first_bar_of_day
        & (weekday == dow)
        & ind["sma_trend"].notna()
        & (close > ind["sma_trend"])
    )

    n = len(df)
    close_vals = close.to_numpy()
    atr_vals = ind["atr14"].to_numpy()
    entry_flags = entry_condition.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = -np.inf

    for i in range(n):
        if not in_position:
            if entry_flags[i]:
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                stop_level = (
                    entry_price - stop_atr * entry_atr
                    if not math.isnan(entry_atr)
                    else -np.inf
                )
                entries_arr[i] = True
        else:
            bars_held = i - entry_idx
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits