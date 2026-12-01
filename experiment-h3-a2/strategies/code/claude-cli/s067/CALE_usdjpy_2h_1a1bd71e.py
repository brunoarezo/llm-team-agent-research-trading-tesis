import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow_in": (1, 4, "int"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, dow_in, hold_bars, stop_atr, atr_n):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    day_key = pd.Series(idx.date, index=idx)

    open_ = df["open"]
    close = df["close"]

    day_open = open_.groupby(day_key).transform("first")
    day_close_running = close.groupby(day_key).cumcount()
    is_first_bar_of_day = day_close_running == 0

    # Referencia al día previo: usar el último close/open cerrado antes del día actual.
    day_first_ts = day_key.groupby(day_key).transform("idxmin")
    prev_day_open = day_open.where(is_first_bar_of_day).ffill().shift(1)
    prev_day_close = close.where(day_key != day_key.shift(1)).ffill()
    # prev_day_close: en cada barra, el último close conocido del día anterior
    last_close_of_day = close.groupby(day_key).transform("last")
    day_change = pd.Series(day_key != day_key.shift(-1), index=idx)
    prev_close_per_day = last_close_of_day.where(day_change).ffill().shift(1)
    prev_open_per_day = day_open.where(is_first_bar_of_day).ffill().shift(1)

    prev_day_return_nonpos = (prev_close_per_day <= prev_open_per_day).astype(float)

    atr = _atr(df, atr_n)

    ind = pd.DataFrame(index=idx)
    ind["dow"] = dow.astype(float)
    ind["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    ind["prev_day_open"] = prev_open_per_day
    ind["prev_day_close"] = prev_close_per_day
    ind["prev_day_return_nonpos"] = prev_day_return_nonpos
    ind["atr"] = atr
    ind["bars_since_day_start"] = day_close_running.astype(float)
    return ind


def generate_signals(df, dow_in, hold_bars, stop_atr, atr_n):
    ind = indicators(df, dow_in, hold_bars, stop_atr, atr_n)

    idx = df.index
    close = df["close"]
    day_key = pd.Series(idx.date, index=idx)

    is_target_dow = (ind["dow"] == float(dow_in))
    is_first_bar = ind["is_first_bar_of_day"] > 0.5
    prev_ok = ind["prev_day_return_nonpos"] > 0.5

    entries = (is_target_dow & is_first_bar & prev_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.values)
    day_key_arr = day_key.values
    close_arr = close.values
    atr_arr = ind["atr"].values

    for pos in entry_positions:
        entry_price = close_arr[pos]
        atr_val = atr_arr[pos]
        entry_day = day_key_arr[pos]

        stop_level = entry_price - stop_atr * atr_val if not np.isnan(atr_val) else -np.inf

        target_time_exit = min(pos + hold_bars, n - 1)

        # Encontrar el fin del día (última barra con misma fecha) desde pos
        exit_pos = None
        for j in range(pos + 1, n):
            same_day = day_key_arr[j] == entry_day
            if not same_day:
                # el día cambió: cerrar en la barra anterior (última del día de entrada)
                exit_pos = j - 1
                break
            if not np.isnan(stop_level) and close_arr[j] < stop_level:
                exit_pos = j
                break
            if j >= target_time_exit:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = n - 1

        if exit_pos > pos:
            exits.iloc[exit_pos] = True
        elif exit_pos == pos and pos < n - 1:
            exits.iloc[pos + 1] = True
        else:
            exits.iloc[pos] = True

    return entries, exits