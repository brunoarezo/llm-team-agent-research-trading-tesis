import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (14, 22, "int"),
    "exit_hour": (14, 22, "int"),
    "trend_window": (60, 200, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_window": (30, 90, "int"),
}


def _atr(df, atr_window):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()
    return atr


def indicators(df, entry_hour, exit_hour, trend_window, stop_atr, atr_window):
    close = df["close"]
    sma = close.rolling(trend_window, min_periods=trend_window).mean()
    atr = _atr(df, atr_window)

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_friday_entry_time = (dow == 4) & (hour >= entry_hour)
    is_sunday_exit_time = (dow == 6) & (hour >= exit_hour)
    is_monday = (dow == 0)

    above_trend = (close > sma).astype(float)

    out = pd.DataFrame(index=idx)
    out["sma_trend"] = sma
    out["atr"] = atr
    out["above_trend"] = above_trend
    out["is_friday_entry_time"] = is_friday_entry_time.astype(float)
    out["is_sunday_exit_time"] = is_sunday_exit_time.astype(float)
    out["is_monday"] = is_monday.astype(float)
    return out


def generate_signals(df, entry_hour, exit_hour, trend_window, stop_atr, atr_window):
    close = df["close"]
    idx = df.index
    n = len(df)

    ind = indicators(df, entry_hour, exit_hour, trend_window, stop_atr, atr_window)
    sma = ind["sma_trend"]
    atr = ind["atr"]

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_friday_entry_time = (dow == 4) & (hour >= entry_hour)
    is_sunday_exit_time = (dow == 6) & (hour >= exit_hour)
    is_monday = (dow == 0)

    above_trend = close > sma
    valid = sma.notna() & atr.notna()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr.values
    friday_ok = (is_friday_entry_time & above_trend & valid).values
    sunday_ok = is_sunday_exit_time.values
    monday_ok = is_monday.values

    in_position = False
    entry_price = np.nan
    entry_week = None
    waiting_monday_exit = False

    # week id to detect "no bars this weekend -> next monday" behavior
    iso = idx.isocalendar()
    week_id = (iso["year"].astype(int) * 100 + iso["week"].astype(int)).values

    for i in range(n):
        if not in_position:
            if friday_ok[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_week = week_id[i]
                waiting_monday_exit = False
        else:
            # stop loss check based on open loss vs ATR
            if not np.isnan(atr_vals[i]):
                open_loss = entry_price - close_vals[i]
                if open_loss > stop_atr * atr_vals[i]:
                    exits[i] = True
                    in_position = False
                    waiting_monday_exit = False
                    continue

            if sunday_ok[i]:
                exits[i] = True
                in_position = False
                waiting_monday_exit = False
                continue

            # detect if the weekend (Sat/Sun) had no valid sunday exit and we've
            # moved into the following week's Monday -> exit on first monday bar
            if monday_ok[i] and week_id[i] != entry_week:
                exits[i] = True
                in_position = False
                waiting_monday_exit = False
                continue

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits