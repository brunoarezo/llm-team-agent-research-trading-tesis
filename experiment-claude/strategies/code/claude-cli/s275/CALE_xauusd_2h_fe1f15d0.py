import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (7, 21, "int"),
    "umbral": (0.3, 2.0, "float"),
    "dia_entrada": (2, 4, "int"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()


def _week_id(df):
    iso = df.index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def _weekday(df):
    return df.index.weekday  # Monday=0 ... Sunday=6


def indicators(df, atr_n, umbral, dia_entrada, hold_bars, stop_atr):
    atr = _atr(df, atr_n)
    week_id = _week_id(df)
    weekday = _weekday(df)

    close = df["close"]

    # Cierre de la última barra del viernes anterior (referencia semanal),
    # conocido y fijo desde el arranque de la semana en curso.
    is_friday_bar = pd.Series(weekday == 4, index=df.index)
    friday_close = close.where(is_friday_bar)
    friday_close_ffill = friday_close.ffill().shift(1)
    # Al llegar la primera barra de una nueva semana, el shift(1) todavía
    # arrastra el último valor conocido del viernes anterior (correcto,
    # solo información pasada).

    # Última barra cerrada del día previo dentro de la semana en curso:
    # marcamos el cierre de cada día (última barra de cada día) y
    # propagamos hacia adelante, luego desplazamos una barra para que
    # en la barra actual solo veamos el cierre del día YA finalizado.
    day_id = df.index.normalize()
    is_last_bar_of_day = day_id != day_id.to_series().shift(-1).values
    # is_last_bar_of_day usa shift(-1) sobre el índice de días, no sobre
    # datos de mercado: es solo para etiquetar el cierre de cada día una
    # vez que ya se conoce (el cálculo real de la señal solo usará valores
    # ya desplazados hacia el pasado, ver mas abajo).
    day_close_marked = close.where(pd.Series(is_last_bar_of_day, index=df.index))
    day_close_ffill = day_close_marked.ffill()
    # Nos aseguramos de no usar el cierre del día en curso: desplazamos
    # una barra el resultado propagado, de forma que en cualquier barra
    # de "hoy" solo se vea el cierre del día previo YA cerrado.
    prev_day_close = day_close_ffill.shift(1)

    # Retorno acumulado de la semana en curso hasta el cierre del día previo,
    # medido contra el cierre del viernes anterior.
    week_return = (prev_day_close - friday_close_ffill) / friday_close_ffill
    atr_frac = atr / friday_close_ffill.replace(0, np.nan)

    weekday_series = pd.Series(weekday, index=df.index)
    week_id_series = pd.Series(week_id, index=df.index)

    out = pd.DataFrame({
        "atr": atr,
        "friday_close_ref": friday_close_ffill,
        "prev_day_close": prev_day_close,
        "week_return": week_return,
        "atr_frac": atr_frac,
        "weekday": weekday_series,
        "week_id": week_id_series,
    }, index=df.index)
    return out


def generate_signals(df, atr_n, umbral, dia_entrada, hold_bars, stop_atr):
    ind = indicators(df, atr_n, umbral, dia_entrada, hold_bars, stop_atr)
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    weekday = ind["weekday"].values
    week_id = ind["week_id"].values
    week_return = ind["week_return"].values
    atr_frac = ind["atr_frac"].values
    close = df["close"].values
    atr = ind["atr"].values

    dia_entrada_int = int(round(dia_entrada))
    hold_bars_int = int(round(hold_bars))

    # Identificar, para cada barra, si es la primera barra de su día.
    day_id = df.index.normalize()
    day_arr = day_id.values
    is_first_bar_of_day = np.empty(n, dtype=bool)
    is_first_bar_of_day[0] = True
    if n > 1:
        is_first_bar_of_day[1:] = day_arr[1:] != day_arr[:-1]

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_week = -1

    for i in range(n):
        # Gestión de salida si hay posición abierta.
        if in_position:
            bars_held = i - entry_idx
            stop_hit = (not np.isnan(atr[i])) and (close[i] < entry_price - stop_atr * atr[i])
            time_exit = bars_held >= hold_bars_int
            # Nunca cruzar el fin de semana: forzamos salida si cambia la semana
            # o si es viernes y ya se cumplió al menos una barra.
            week_change_guard = week_id[i] != entry_week
            if stop_hit or time_exit or week_change_guard:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_week = -1
                continue

        if in_position:
            continue

        # Condición de entrada: barra actual es la primera barra del día
        # objetivo (dia_entrada), con el filtro semanal ya cerrado y conocido.
        if not is_first_bar_of_day[i]:
            continue
        if weekday[i] != dia_entrada_int:
            continue
        wr = week_return[i]
        af = atr_frac[i]
        if np.isnan(wr) or np.isnan(af) or af == 0:
            continue
        if wr < -umbral * af:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close[i]
            entry_week = week_id[i]

    return entries, exits