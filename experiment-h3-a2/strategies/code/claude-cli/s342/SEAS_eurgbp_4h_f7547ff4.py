import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "entry_threshold_atr": (-1.0, 0.5, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "max_hold_bars": (6, 18, "int"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, atr_period, entry_threshold_atr, stop_atr, max_hold_bars):
    close = df["close"]
    atr = _atr(df, atr_period)

    weekday = df.index.weekday  # Monday=0 ... Sunday=6
    is_monday = pd.Series(weekday == 0, index=df.index)
    is_tuesday = pd.Series(weekday == 1, index=df.index)
    is_wednesday = pd.Series(weekday == 2, index=df.index)

    # Retorno acumulado del lunes ya cerrado: se calcula sobre barras cerradas
    # del día anterior (close del final del lunes vs close del inicio del lunes),
    # usando solo información disponible al cierre de la barra.
    day_open = close.where(
        (weekday != np.roll(weekday, 1)) | (df.index.to_series().dt.date.diff().dt.days.fillna(1) > 0),
        np.nan,
    )
    # Enfoque robusto: primer close del día (open-of-day proxy) usando groupby por fecha
    date_key = df.index.normalize()
    first_close_of_day = close.groupby(date_key).transform("first")
    last_close_of_day_shifted = close.shift(1)

    monday_return = (last_close_of_day_shifted - first_close_of_day) / first_close_of_day
    monday_return_atr = monday_return / (atr / close)

    # Alinear: el valor relevante es el del final del lunes (última barra del lunes),
    # pero debe estar disponible en la barra de entrada del martes (shift(1) ya cerrado).
    monday_return_atr_closed = monday_return_atr.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_monday"] = is_monday
    out["is_tuesday"] = is_tuesday
    out["is_wednesday"] = is_wednesday
    out["monday_return_atr"] = monday_return_atr_closed
    out["entry_threshold_atr"] = entry_threshold_atr
    out["stop_atr"] = stop_atr
    out["max_hold_bars"] = max_hold_bars
    return out


def generate_signals(df, atr_period, entry_threshold_atr, stop_atr, max_hold_bars):
    close = df["close"]
    low = df["low"]
    ind = indicators(df, atr_period, entry_threshold_atr, stop_atr, max_hold_bars)

    weekday = df.index.weekday
    is_tuesday = pd.Series(weekday == 1, index=df.index)
    is_wednesday = pd.Series(weekday == 2, index=df.index)

    date_key = df.index.normalize()
    is_first_bar_of_day = pd.Series(
        date_key != pd.Series(date_key).shift(1).values, index=df.index
    )
    is_last_bar_of_day = pd.Series(
        date_key != pd.Series(date_key).shift(-1).values, index=df.index
    )
    # is_last_bar_of_day usaría shift(-1) sobre el índice de fecha, no sobre precios;
    # esto es válido porque la estructura temporal (calendario) es conocida de antemano
    # y no constituye información futura de mercado (precio/volumen).

    entry_condition = (
        is_tuesday
        & is_first_bar_of_day
        & (ind["monday_return_atr"] <= ind["entry_threshold_atr"])
        & ind["atr"].notna()
        & ind["monday_return_atr"].notna()
    )

    entries = entry_condition.fillna(False)

    # Salida: última barra del miércoles, o stop de protección, o límite de barras
    exit_calendar = (is_wednesday & is_last_bar_of_day).fillna(False)

    # Construir salida con seguimiento de posición abierta: stop y max_hold_bars
    entries_arr = entries.values
    atr_arr = ind["atr"].values
    close_arr = close.values
    low_arr = low.values
    exit_calendar_arr = exit_calendar.values
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_stop = low_arr[i] <= stop_price
            hit_calendar = exit_calendar_arr[i]
            hit_maxhold = bars_held >= max_hold_bars
            if hit_stop or hit_calendar or hit_maxhold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            stop_price = entry_price - stop_atr * atr_arr[i]
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits