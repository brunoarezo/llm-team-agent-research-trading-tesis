import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (0, 6, "int"),
    "ventana_h": (2, 8, "int"),
    "h_salida": (6, 12, "int"),
    "umbral": (0.3, 3.0, "float"),
    "hold_max": (2, 12, "int"),
}


def _prev_close_daily(df):
    day = df.index.normalize()
    last_close_by_day = df["close"].groupby(day).last()
    prev_close_by_day = last_close_by_day.shift(1)
    prev_close = day.to_series(index=df.index).map(prev_close_by_day)
    return prev_close


def indicators(df, h_ini, ventana_h, h_salida, umbral, hold_max):
    hour = df.index.hour

    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close_bar = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close_bar).abs(),
        (low - prev_close_bar).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    prev_session_close = _prev_close_daily(df)

    ret_from_prev_close = close - prev_session_close
    ret_in_atr = ret_from_prev_close / atr14.replace(0, np.nan)

    h_end = (h_ini + ventana_h) % 24
    if h_ini <= h_end:
        in_window = (hour >= h_ini) & (hour <= h_end)
    else:
        in_window = (hour >= h_ini) | (hour <= h_end)
    in_window = pd.Series(in_window, index=df.index)

    is_exit_hour = pd.Series(hour == (h_salida % 24), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["prev_session_close"] = prev_session_close
    out["ret_from_prev_close"] = ret_from_prev_close
    out["ret_in_atr"] = ret_in_atr
    out["in_window"] = in_window.astype(float)
    out["is_exit_hour"] = is_exit_hour.astype(float)
    return out


def generate_signals(df, h_ini, ventana_h, h_salida, umbral, hold_max):
    ind = indicators(df, h_ini, ventana_h, h_salida, umbral, hold_max)

    in_window = ind["in_window"].astype(bool)
    is_exit_hour = ind["is_exit_hour"].astype(bool)
    ret_in_atr = ind["ret_in_atr"]

    valid = ret_in_atr.notna()

    entries = in_window & valid & (ret_in_atr < -umbral)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entries_arr = entries.to_numpy()
    exit_hour_arr = is_exit_hour.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if exit_hour_arr[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries & ~exits

    return entries, exits