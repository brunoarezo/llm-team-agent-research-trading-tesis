import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 20, "int"),
    "umbral_debilidad": (-0.05, 0.05, "float"),
    "hold_bars": (3, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _weekly_return_prev_completed(df):
    """
    Devuelve, para cada barra, el retorno de la ULTIMA semana de calendario
    ya cerrada por completo respecto a la semana anterior a esa.

    Construccion sin lookahead:
    1. Se agrupan las barras por semana (ancla viernes: W-FRI), obteniendo
       el ultimo close de cada semana -> serie indexada por periodo.
    2. Se calcula el retorno semana-a-semana con pct_change sobre esa serie
       agregada (retorno de la semana P respecto a P-1).
    3. Se desplaza esa serie UNA posicion hacia adelante en el tiempo
       (shift(1), no negativo): el valor asociado al periodo P pasa a ser
       el retorno de la semana P-1 respecto a P-2, es decir, un dato que ya
       estaba completo y disponible antes de que empezara la semana P.
    4. Ese valor por periodo se mapea de vuelta a cada barra segun la
       semana (periodo) a la que pertenece esa barra. Como el valor mapeado
       a la semana P solo depende de semanas estrictamente anteriores a P,
       cualquier barra de la semana P (incluida la primera, el lunes) puede
       usarlo sin ver nada del futuro.
    """
    week_id = pd.Series(df.index.to_period("W-FRI"), index=df.index)

    weekly_close = df["close"].groupby(week_id).last()
    weekly_ret = weekly_close.pct_change()
    weekly_ret_prev_by_period = weekly_ret.shift(1)

    weekly_ret_prev = week_id.map(weekly_ret_prev_by_period)
    weekly_ret_prev.index = df.index
    return week_id, weekly_ret_prev.astype(float)


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    return atr


def indicators(df, hora_inicio, umbral_debilidad, hold_bars, stop_atr):
    _, weekly_ret_prev = _weekly_return_prev_completed(df)
    atr = _atr14(df)

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday
    out["hour"] = hour
    out["weekly_ret_prev"] = weekly_ret_prev
    out["atr"] = atr
    return out


def generate_signals(df, hora_inicio, umbral_debilidad, hold_bars, stop_atr):
    ind = indicators(df, hora_inicio, umbral_debilidad, hold_bars, stop_atr)

    week_id, weekly_ret_prev = _weekly_return_prev_completed(df)

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Candidata: barra de lunes con hora >= hora_inicio.
    entry_candidate = (weekday == 0) & (hour >= hora_inicio)

    # Nos quedamos solo con la PRIMERA barra que cumple la condicion dentro
    # de cada semana (evita multiples entradas el mismo lunes).
    cand_int = entry_candidate.astype(int)
    first_in_week = cand_int.groupby(week_id).cumsum() == 1

    weak_week = weekly_ret_prev < umbral_debilidad
    weak_week = weak_week.fillna(False)

    entries = entry_candidate & first_in_week & weak_week
    entries = entries.fillna(False)

    atr = ind["atr"]
    fill_span = max(int(hold_bars) - 1, 0)

    # Low y ATR de la barra de entrada, propagados hacia adelante solo
    # mientras dura la ventana de holding (informacion pasada -> presente).
    entry_low = df["low"].where(entries).ffill(limit=fill_span)
    entry_atr = atr.where(entries).ffill(limit=fill_span)

    stop_level = entry_low - stop_atr * entry_atr
    stop_exit = (df["close"] < stop_level) & entry_low.notna()

    # Salida por tiempo: hold_bars barras despues de cada entrada.
    time_exit = entries.shift(int(hold_bars)).fillna(False)

    exits = (stop_exit.fillna(False) | time_exit) & (~entries)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits