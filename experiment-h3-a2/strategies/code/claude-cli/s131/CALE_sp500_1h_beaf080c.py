import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_hour_start": (12, 15, "int"),
    "open_hour_end": (14, 17, "int"),
    "trend_n": (10, 80, "int"),
    "atr_n": (5, 30, "int"),
    "take_atr": (0.5, 4.0, "float"),
}

HOLD_BARS = 6  # cubre el resto de la sesion americana, no es libre: mismo valor siempre


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, open_hour_start, open_hour_end, trend_n, atr_n, take_atr):
    idx = df.index
    day = pd.Series(idx.date, index=idx)

    # cierre del ultimo dato disponible del dia anterior (prev_close), sin usar info futura
    last_close_per_day = df["close"].groupby(day).last()
    day_shifted = last_close_per_day.shift(1)
    prev_close = day.map(day_shifted)
    prev_close = pd.Series(prev_close.values, index=idx)

    ma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()
    atr = _atr(df, atr_n)

    hour = pd.Series(idx.hour, index=idx)
    is_open_window = (hour >= open_hour_start) & (hour < open_hour_end)

    # primera barra del dia dentro de la franja de apertura americana
    is_open_window_int = is_open_window.astype(int)
    day_change = day.ne(day.shift(1))
    first_of_window = is_open_window & (
        (is_open_window_int.groupby(day).cumsum() == 1)
    )

    take_level = prev_close + take_atr * atr

    out = pd.DataFrame({
        "prev_close": prev_close,
        "ma_trend": ma_trend,
        "atr": atr,
        "take_level": take_level,
        "is_open_bar": first_of_window.astype(float),
    }, index=idx)
    return out


def generate_signals(df, open_hour_start, open_hour_end, trend_n, atr_n, take_atr):
    ind = indicators(df, open_hour_start, open_hour_end, trend_n, atr_n, take_atr)

    close = df["close"]
    prev_close = ind["prev_close"]
    ma_trend = ind["ma_trend"]
    take_level = ind["take_level"]
    is_open_bar = ind["is_open_bar"] > 0.5

    valid = prev_close.notna() & ma_trend.notna() & take_level.notna()

    entry_condition = (
        is_open_bar
        & valid
        & (close < prev_close)
        & (close > ma_trend)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entry_condition.to_numpy())

    in_position = False
    position_end_idx = -1
    take_lvl_active = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)
    close_arr = close.to_numpy()
    take_arr = take_level.to_numpy()
    entry_set = set(entry_positions.tolist())

    i = 0
    while i < n:
        if not in_position:
            if i in entry_set:
                entries_arr[i] = True
                in_position = True
                position_end_idx = min(i + HOLD_BARS, n - 1)
                take_lvl_active = take_arr[i]
        else:
            hit_take = (not np.isnan(take_lvl_active)) and (close_arr[i] > take_lvl_active)
            if i >= position_end_idx or hit_take:
                exits_arr[i] = True
                in_position = False
                take_lvl_active = np.nan
        i += 1

    if in_position:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits