import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 8, "int"),
    "sma_n": (20, 200, "int"),
    "hold_bars": (4, 16, "int"),
    "stop_n": (5, 40, "int"),
}


def indicators(df, hora_entrada, sma_n, hold_bars, stop_n):
    sma = df["close"].rolling(sma_n).mean()
    trend_ok = (df["close"] > sma).astype(float)
    rolling_low = df["low"].rolling(stop_n).min()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["trend_ok"] = trend_ok
    out["rolling_low_stop"] = rolling_low
    out["hour"] = df.index.hour.astype(float)
    return out


def generate_signals(df, hora_entrada, sma_n, hold_bars, stop_n):
    close = df["close"]
    low = df["low"]

    sma_prev = close.shift(1).rolling(sma_n).mean()
    close_prev = close.shift(1)
    trend_ok = close_prev > sma_prev

    hour = pd.Series(df.index.hour, index=df.index)
    is_entry_hour = hour == hora_entrada

    day = pd.Series(df.index.date, index=df.index)
    first_of_day = ~day.duplicated(keep="first")

    raw_entry = is_entry_hour & trend_ok
    # una sola entrada por día natural: solo la primera barra elegible de cada día
    already_entered_today = pd.Series(False, index=df.index)
    entries = pd.Series(False, index=df.index)

    current_day = None
    entered_today = False
    entry_vals = raw_entry.values
    days_vals = day.values
    entries_arr = np.zeros(len(df), dtype=bool)
    for i in range(len(df)):
        if days_vals[i] != current_day:
            current_day = days_vals[i]
            entered_today = False
        if entry_vals[i] and not entered_today:
            entries_arr[i] = True
            entered_today = True
    entries = pd.Series(entries_arr, index=df.index)

    # stop de referencia: mínimo de las stop_n barras previas a la entrada (no incluye la barra de entrada)
    rolling_low_prev = low.shift(1).rolling(stop_n).min()

    exits_arr = np.zeros(len(df), dtype=bool)
    n = len(df)
    in_position = False
    bars_held = 0
    stop_level = np.nan

    close_vals = close.values
    entries_vals = entries.values
    rolling_low_prev_vals = rolling_low_prev.values

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_time_stop = bars_held >= hold_bars
            hit_price_stop = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            if hit_time_stop or hit_price_stop:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                stop_level = np.nan
        if entries_vals[i] and not in_position:
            in_position = True
            bars_held = 0
            stop_level = rolling_low_prev_vals[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits