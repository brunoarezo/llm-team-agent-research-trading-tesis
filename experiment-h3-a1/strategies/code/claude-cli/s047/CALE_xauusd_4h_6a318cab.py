import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "trend_n": (3, 20, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_pct": (0.01, 0.06, "float"),
}


def indicators(df, dow_entry, trend_n, hold_bars, stop_pct):
    close = df["close"]

    # Retorno de tendencia sobre las últimas trend_n barras cerradas (sin usar la barra actual)
    trend_return = close.shift(1) / close.shift(1 + trend_n) - 1.0

    # Día de la semana de cada barra (0=lunes)
    day_of_week = pd.Series(df.index.dayofweek, index=df.index)

    # Marca la primera barra de 4h de cada día (cambio de fecha respecto a la barra anterior)
    date_only = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = date_only != date_only.shift(1)
    is_first_bar_of_day.iloc[0] = True

    out = pd.DataFrame(index=df.index)
    out["trend_return"] = trend_return
    out["day_of_week"] = day_of_week
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    return out


def generate_signals(df, dow_entry, trend_n, hold_bars, stop_pct):
    ind = indicators(df, dow_entry, trend_n, hold_bars, stop_pct)
    close = df["close"]
    n = len(df)

    is_target_dow = ind["day_of_week"] == dow_entry
    is_first_bar = ind["is_first_bar_of_day"] > 0.5
    trend_ok = ind["trend_return"] >= 0.0

    entries = (is_target_dow & is_first_bar & trend_ok).fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_stop = close_arr[i] < entry_price * (1.0 - stop_pct)
            hit_time = bars_since_entry >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_since_entry = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits