import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_entry": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (3, 24, "int"),
    "atr_median_window": (50, 400, "int"),
}

SESSION_START_HOUR = 8   # apertura de la ventana europea (hora del servidor)
SESSION_END_HOUR = 16    # cierre de la ventana europea (exclusivo); ultima barra = 15


def indicators(df, d_entry, atr_n, hold_max, atr_median_window):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    day = df.index.normalize()
    day_mean = close.groupby(day).transform(lambda x: x.expanding().mean())

    atr_safe = atr.replace(0.0, np.nan)
    d = (close - day_mean) / atr_safe

    atr_median = atr.rolling(atr_median_window, min_periods=atr_median_window).median()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "day_mean": day_mean,
            "d": d,
            "atr_median": atr_median,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, d_entry, atr_n, hold_max, atr_median_window):
    ind = indicators(df, d_entry, atr_n, hold_max, atr_median_window)

    d_arr = ind["d"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    atr_med_arr = ind["atr_median"].to_numpy()
    hour_arr = ind["hour"].to_numpy()
    day_arr = df.index.normalize().to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_day = None
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            d_val = d_arr[i]
            is_session_close = (
                hour_arr[i] == SESSION_END_HOUR - 1
            ) and (day_arr[i] == entry_day)
            reverted = (not np.isnan(d_val)) and d_val >= 0.0
            timed_out = bars_held >= hold_max

            if reverted or is_session_close or timed_out:
                exits[i] = True
                in_position = False
                entry_day = None
                bars_held = 0
        else:
            d_val = d_arr[i]
            atr_val = atr_arr[i]
            atr_med_val = atr_med_arr[i]
            h = hour_arr[i]

            if (
                not np.isnan(d_val)
                and not np.isnan(atr_med_val)
                and not np.isnan(atr_val)
                and d_val < -d_entry
                and SESSION_START_HOUR <= h < SESSION_END_HOUR
                and atr_val > atr_med_val
            ):
                entries[i] = True
                in_position = True
                entry_day = day_arr[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits