import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (5, 60, "int"),
    "max_bar_in_week": (1, 20, "int"),
    "hold_bars": (1, 15, "int"),
    "stop_n": (3, 30, "int"),
}


def _expiry_week_calendar(df):
    """Estructura calendario derivada UNICAMENTE del DatetimeIndex (no del
    precio): tercer viernes del mes, semana de vencimiento (lunes-viernes),
    sesion europea y ultima barra de cada semana de vencimiento.

    El tercer viernes de un mes es conocido de antemano en cuanto se conoce
    el mes -> no introduce informacion futura sobre el precio.
    """
    idx = df.index

    month_start = idx.to_period("M").to_timestamp()
    first_friday = month_start + pd.to_timedelta((4 - month_start.dayofweek) % 7, unit="D")
    third_friday = first_friday + pd.Timedelta(days=14)
    week_start = third_friday - pd.Timedelta(days=4)
    week_end = third_friday

    date_only = idx.normalize()
    is_expiry_week = pd.Series((date_only >= week_start) & (date_only <= week_end), index=idx)

    hour = idx.hour
    is_session = pd.Series((hour >= 7) & (hour < 21), index=idx)

    # clave que agrupa todas las barras de una misma semana de vencimiento
    week_key = pd.Series(np.where(is_expiry_week.to_numpy(), third_friday.asi8, -1), index=idx)
    is_last_bar_of_week = (week_key.groupby(week_key).cumcount(ascending=False) == 0) & is_expiry_week

    return is_expiry_week, is_session, is_last_bar_of_week


def indicators(df, ma_n, max_bar_in_week, hold_bars, stop_n):
    close = df["close"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    # minimo de las 'stop_n' barras PREVIAS a la barra actual (excluida), causal
    stop_level = low.rolling(stop_n, min_periods=stop_n).min().shift(1)

    is_expiry_week, is_session, is_last_bar_of_week = _expiry_week_calendar(df)

    eligible = is_expiry_week & is_session
    # nuevo bloque cada vez que is_expiry_week cambia de valor (comparacion
    # con el valor previo, shift(1): totalmente causal)
    block_id = (is_expiry_week != is_expiry_week.shift(1)).cumsum()
    bar_in_week = eligible.astype(int).groupby(block_id).cumsum()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["stop_level"] = stop_level
    out["is_expiry_week"] = is_expiry_week.astype(float)
    out["is_session"] = is_session.astype(float)
    out["bar_in_week"] = bar_in_week.astype(float)
    out["is_last_bar_of_week"] = is_last_bar_of_week.astype(float)
    return out


def generate_signals(df, ma_n, max_bar_in_week, hold_bars, stop_n):
    close = df["close"]
    ind = indicators(df, ma_n, max_bar_in_week, hold_bars, stop_n)

    ma = ind["ma"]
    stop_level_raw = ind["stop_level"]
    is_expiry_week = ind["is_expiry_week"] > 0.5
    is_session = ind["is_session"] > 0.5
    bar_in_week = ind["bar_in_week"]
    is_last_bar_of_week = ind["is_last_bar_of_week"] > 0.5

    prev_close = close.shift(1)
    prev_ma = ma.shift(1)

    eligible_entry = (
        is_expiry_week
        & is_session
        & (bar_in_week <= max_bar_in_week)
        & (prev_close > prev_ma)
        & prev_close.notna()
        & prev_ma.notna()
    )

    n = len(df)
    close_arr = close.to_numpy(dtype=float)
    stop_arr = stop_level_raw.to_numpy(dtype=float)
    eligible_arr = eligible_entry.to_numpy()
    last_bar_arr = is_last_bar_of_week.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    stop_price = float("nan")

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_stop = (not math.isnan(stop_price)) and (close_arr[i] < stop_price)
            hit_time = bars_held >= hold_bars
            hit_week_end = bool(last_bar_arr[i])
            if hit_stop or hit_time or hit_week_end:
                exits[i] = True
                in_position = False
                bars_held = 0
                stop_price = float("nan")
                continue

        if (not in_position) and eligible_arr[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            stop_price = stop_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits