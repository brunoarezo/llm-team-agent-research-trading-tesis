import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_win": (2, 20, "int"),
}


def indicators(df, ma_len, hold_bars, stop_win):
    close = df["close"]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Cierre del viernes anterior: último cierre disponible con dow == 4,
    # propagado hacia adelante (solo usa información pasada).
    friday_close = close.where(dow == 4).ffill()
    friday_close_prev = friday_close.shift(1)

    week_return = (close - friday_close_prev) / friday_close_prev

    stop_level = close.rolling(window=stop_win, min_periods=stop_win).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dow"] = dow
    out["week_return"] = week_return
    out["stop_level"] = stop_level
    return out


def generate_signals(df, ma_len, hold_bars, stop_win):
    close = df["close"]
    ind = indicators(df, ma_len, hold_bars, stop_win)

    dow = ind["dow"]
    is_wednesday = dow == 2
    # primera barra del miércoles: la anterior no es miércoles (o inicio de serie)
    prev_dow = dow.shift(1)
    first_bar_of_wednesday = is_wednesday & (prev_dow != 2)

    uptrend = close > ind["ma"]
    week_up = ind["week_return"] > 0

    entries = first_bar_of_wednesday & uptrend & week_up
    entries = entries.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    stop_arr = ind["stop_level"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            timed_out = bars_held >= hold_bars
            stopped = (not np.isnan(stop_arr[i])) and (close_arr[i] < stop_arr[i])
            if timed_out or stopped:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits