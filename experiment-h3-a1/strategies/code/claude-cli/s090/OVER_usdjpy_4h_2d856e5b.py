import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "hold_bars": (3, 15, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n).mean()


def indicators(df, ma_n, hold_bars, stop_atr, atr_n):
    ma = df["close"].rolling(ma_n).mean()
    atr = _atr(df, atr_n)

    # Retorno acumulado de la semana en curso hasta la barra actual,
    # calculado únicamente con datos pasados/presentes (sin look-ahead).
    week_id = df.index.to_series().dt.isocalendar().year.astype(str) + "-" + \
        df.index.to_series().dt.isocalendar().week.astype(str)
    week_open = df["close"].groupby(week_id).transform("first")
    week_return = (df["close"] / week_open) - 1.0

    is_friday = df.index.to_series().dt.dayofweek == 4

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["week_return"] = week_return
    out["is_friday"] = is_friday.astype(int)
    out["above_ma"] = (df["close"] > ma).astype(int)
    return out


def generate_signals(df, ma_n, hold_bars, stop_atr, atr_n):
    ind = indicators(df, ma_n, hold_bars, stop_atr, atr_n)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    ma_arr = ind["ma"].values
    atr_arr = ind["atr"].values
    week_ret_arr = ind["week_return"].values
    is_friday_arr = ind["is_friday"].values.astype(bool)

    valid = ~np.isnan(ma_arr) & ~np.isnan(atr_arr) & ~np.isnan(week_ret_arr)

    raw_entry = (
        is_friday_arr
        & valid
        & (close > ma_arr)
        & (week_ret_arr > 0.0)
    )

    in_position = False
    entry_price = 0.0
    bars_since_entry = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            stop_level = entry_price - stop_atr * atr_arr[i] if not np.isnan(atr_arr[i]) else -np.inf
            hit_stop = close[i] < stop_level
            time_exit = bars_since_entry >= hold_bars
            if hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = 0.0
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits