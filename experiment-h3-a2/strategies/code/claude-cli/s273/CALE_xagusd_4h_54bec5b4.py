import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 2, "int"),
    "dia_salida": (2, 4, "int"),
    "hold_bars": (6, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "n_atr": (5, 30, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    return atr


def _week_close_prev(df):
    # Cierre de la última barra de la semana previa, disponible desde la
    # primera barra de la semana actual (sin usar información futura).
    week_id = df.index.isocalendar().year.astype(str) + "-" + df.index.isocalendar().week.astype(str)
    week_id = pd.Series(week_id.values, index=df.index)
    is_new_week = week_id.ne(week_id.shift(1))
    last_close = df["close"].shift(1)
    # Propaga el último close conocido antes del cambio de semana:
    # como last_close es el close de la barra anterior, en la primera
    # barra de cada semana ya contiene el cierre de la última barra de
    # la semana previa. Solo hay que mantenerlo fijo durante toda la semana.
    prev_week_close = last_close.where(is_new_week).ffill()
    return prev_week_close


def indicators(df, dia_entrada, dia_salida, hold_bars, k_atr, n_atr):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    week_id = pd.Series(
        df.index.isocalendar().year.astype(str) + "-" + df.index.isocalendar().week.astype(str),
        index=df.index,
    )
    is_new_week = week_id.ne(week_id.shift(1))

    atr = _atr(df, n_atr)
    prev_week_close = _week_close_prev(df)

    # Barra de entrada: primera barra cerrada del día_entrada dentro de su semana.
    is_dia_entrada = dow.eq(dia_entrada)
    first_bar_of_day = is_dia_entrada & (~is_dia_entrada.shift(1).fillna(False))
    # además debe ser efectivamente la primera del día (compara fecha calendario)
    date_only = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_calendar_day = date_only.ne(date_only.shift(1))
    entry_bar_flag = is_dia_entrada & is_first_bar_of_calendar_day

    is_dia_salida = dow.eq(dia_salida)
    exit_bar_flag = is_dia_salida & is_first_bar_of_calendar_day

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["atr"] = atr
    out["prev_week_close"] = prev_week_close
    out["entry_bar_flag"] = entry_bar_flag.astype(float)
    out["exit_bar_flag"] = exit_bar_flag.astype(float)
    out["close_lt_prev_week_close"] = (df["close"] < prev_week_close).astype(float)
    return out


def generate_signals(df, dia_entrada, dia_salida, hold_bars, k_atr, n_atr):
    ind = indicators(df, dia_entrada, dia_salida, hold_bars, k_atr, n_atr)

    entry_bar_flag = ind["entry_bar_flag"].astype(bool)
    exit_bar_flag = ind["exit_bar_flag"].astype(bool)
    prev_week_close = ind["prev_week_close"]
    atr = ind["atr"]

    close = df["close"]
    low = df["low"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    stop_level = np.nan

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = atr.to_numpy()
    prev_wc_arr = prev_week_close.to_numpy()
    entry_flag_arr = entry_bar_flag.to_numpy()
    exit_flag_arr = exit_bar_flag.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_arr[i]

        if in_position:
            bars_in_pos += 1
            hit_time = bars_in_pos >= hold_bars
            hit_day = exit_flag_arr[i]
            hit_stop = (not np.isnan(stop_level)) and (c < stop_level)
            if hit_time or hit_day or hit_stop:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                stop_level = np.nan
            continue

        if entry_flag_arr[i]:
            pwc = prev_wc_arr[i]
            a = atr_arr[i]
            if not np.isnan(pwc) and not np.isnan(a) and c < pwc:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
                stop_level = low_arr[i] - k_atr * a

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits