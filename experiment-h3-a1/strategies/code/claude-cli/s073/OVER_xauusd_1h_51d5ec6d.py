import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),
    "hora_salida": (2, 9, "int"),
    "n_rango": (10, 60, "int"),
    "rango_max": (1.2, 3.0, "float"),
    "max_hold_bars": (6, 16, "int"),
}


def _session_return_and_range(df, hora_cierre):
    """
    Para cada barra que abre a hora_cierre, calcula el retorno y el rango
    de la sesión "americana" previa (desde la barra que abre a hora_cierre
    del día anterior, hasta la barra que cierra justo antes de la actual).
    Todo se construye con datos ya cerrados (shift positivo).
    """
    idx = df.index
    hours = idx.hour

    is_close_bar = (hours == hora_cierre).astype(int)

    # id de sesión: se incrementa cada vez que aparece una barra de cierre
    session_id = pd.Series(is_close_bar, index=idx).cumsum()

    close = df["close"]
    high = df["high"]
    low = df["low"]
    op = df["open"]

    tmp = pd.DataFrame(index=idx)
    tmp["session_id"] = session_id
    tmp["open"] = op
    tmp["high"] = high
    tmp["low"] = low
    tmp["close"] = close

    # agregados por sesión, usando solo barras ya formadas
    grp = tmp.groupby("session_id")
    sess_open = grp["open"].transform("first")
    sess_close = grp["close"].transform("last")
    sess_high = grp["high"].transform("max")
    sess_low = grp["low"].transform("min")

    sess_return = (sess_close - sess_open) / sess_open
    sess_range = (sess_high - sess_low) / sess_open

    # valor de la sesión completada, visible solo en la primera barra de la
    # sesión siguiente (que es la barra de cierre = hora_cierre)
    last_bar_of_session = tmp.groupby("session_id").cumcount(ascending=False) == 0

    sess_return_completed = sess_return.where(last_bar_of_session)
    sess_range_completed = sess_range.where(last_bar_of_session)

    # propagar el último valor de sesión completada hacia adelante y luego
    # desplazar una barra para que en la barra de cierre actual se vea el
    # valor de la sesión que JUSTO terminó en la barra anterior
    sess_return_ffill = sess_return_completed.ffill().shift(1)
    sess_range_ffill = sess_range_completed.ffill().shift(1)

    return sess_return_ffill, sess_range_ffill


def indicators(df, hora_cierre, hora_salida, n_rango, rango_max, max_hold_bars):
    hora_cierre = int(round(hora_cierre))
    n_rango = int(round(n_rango))

    sess_return, sess_range = _session_return_and_range(df, hora_cierre)

    rango_medio = sess_range.rolling(window=n_rango, min_periods=max(2, n_rango // 2)).mean().shift(1)

    is_close_bar = (df.index.hour == hora_cierre)

    out = pd.DataFrame(index=df.index)
    out["sesion_retorno_prev"] = sess_return
    out["sesion_rango_prev"] = sess_range
    out["rango_medio_n"] = rango_medio
    out["ratio_rango"] = sess_range / rango_medio
    out["es_barra_cierre"] = is_close_bar.astype(int)
    out["es_barra_salida"] = (df.index.hour == int(round(hora_salida))).astype(int)

    return out


def generate_signals(df, hora_cierre, hora_salida, n_rango, rango_max, max_hold_bars):
    hora_cierre = int(round(hora_cierre))
    hora_salida = int(round(hora_salida))
    n_rango = int(round(n_rango))
    max_hold_bars = int(round(max_hold_bars))

    ind = indicators(
        df,
        hora_cierre=hora_cierre,
        hora_salida=hora_salida,
        n_rango=n_rango,
        rango_max=rango_max,
        max_hold_bars=max_hold_bars,
    )

    sesion_debil = ind["sesion_retorno_prev"] < 0
    rango_ok = ind["ratio_rango"] <= rango_max
    es_barra_cierre = ind["es_barra_cierre"] == 1

    raw_entries = es_barra_cierre & sesion_debil & rango_ok
    raw_entries = raw_entries.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_i = -1

    hours = df.index.hour

    for i in range(n):
        if in_position:
            bars_held += 1
            reached_exit_hour = hours[i] == hora_salida
            timed_out = bars_held >= max_hold_bars
            if (reached_exit_hour or timed_out) and i > entry_i:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_i = -1
                continue

        if not in_position and raw_entries.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_i = i

    # cerrar cualquier posición abierta al final de la serie
    if in_position and entry_i >= 0 and entry_i < n - 1:
        exits.iloc[n - 1] = True

    return entries, exits