import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (5, 22, "int"),   # posicion (contada hacia ADELANTE) de la barra de viernes en la que se entra
    "stress_k": (0.5, 3.5, "float"),  # multiplicador de la desviacion semanal para el filtro de estres
    "vol_win": (4, 40, "int"),        # nº de semanas pasadas para estimar la volatilidad semanal
    "hold_bars": (1, 10, "int"),      # nº de barras de la sesion del lunes que se mantiene la posicion
}


def _compute(df, hora_entrada, stress_k, vol_win, hold_bars):
    idx = df.index
    close = df["close"]

    iso = idx.isocalendar()
    week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_id = pd.Series(week_id.values, index=idx)

    dow = pd.Series(idx.dayofweek, index=idx)
    is_monday = dow == 0
    is_friday = dow == 4

    # Ancla del lunes: primer cierre del lunes de cada semana. ffill() solo
    # propaga hacia adelante un valor YA observado (nunca mira al futuro).
    monday_close_raw = close.where(is_monday)
    monday_anchor = monday_close_raw.groupby(week_id).ffill()

    # Retorno de la semana en curso hasta la barra actual (ya cerrada).
    ret_week_so_far = close / monday_anchor - 1.0

    # Posicion del viernes contada hacia ADELANTE dentro de su semana
    # (cumsum = conteo de prefijo): en la barra i solo suma banderas de
    # barras <= i, nunca necesita saber cuantas barras de viernes faltan.
    # Esto sustituye el "contar hacia atras desde el cierre semanal" del
    # enunciado original, que exigia conocer el tamaño total del viernes
    # (dato futuro) antes de que la semana terminara.
    friday_pos = is_friday.astype(np.int64).groupby(week_id).cumsum()

    # Misma idea para el lunes: posicion de la barra dentro de la sesion
    # del lunes, contada desde su apertura (conteo de prefijo, sin mirar
    # cuantas barras quedan en la sesion).
    monday_pos = is_monday.astype(np.int64).groupby(week_id).cumsum()

    # Volatilidad semanal usando SOLO semanas ya completadas. Se arma un
    # resumen de una fila por semana y se desplaza UNA posicion en el eje
    # semanal (shift hacia atras = dato pasado) antes de mapearlo a las
    # barras: la semana W solo ve las semanas W-1, W-2, ..., W-vol_win.
    weekly = pd.DataFrame(
        {
            "week_id": week_id.values,
            "close": close.values,
            "monday_anchor": monday_anchor.values,
        },
        index=idx,
    )
    weekly_summary = weekly.groupby("week_id").last().sort_index()
    weekly_summary["week_ret"] = (
        weekly_summary["close"] / weekly_summary["monday_anchor"] - 1.0
    )
    weekly_vol = weekly_summary["week_ret"].rolling(vol_win, min_periods=vol_win).std()
    weekly_vol_prior = weekly_vol.shift(1)  # desplazamiento semanal hacia el pasado

    weekly_vol_mapped = week_id.map(weekly_vol_prior)

    # Fin de la sesion del lunes detectado con datos PASADOS: shift(1) mira
    # hacia atras (la barra anterior), nunca hacia adelante. Se activa en
    # la primera barra que ya no es lunes tras una barra que si lo era.
    prev_dow = dow.shift(1)
    monday_just_ended = (prev_dow == 0) & (dow != 0)
    last_monday_pos = monday_pos.shift(1)

    out = pd.DataFrame(index=idx)
    out["ret_week_so_far"] = ret_week_so_far
    out["weekly_vol_prior"] = weekly_vol_mapped
    out["stress_floor"] = -stress_k * weekly_vol_mapped
    out["friday_pos"] = friday_pos.astype(float)
    out["monday_pos"] = monday_pos.astype(float)
    out["last_monday_pos"] = last_monday_pos
    out["monday_just_ended"] = monday_just_ended.astype(np.int64)
    out["is_friday"] = is_friday.astype(np.int64)
    out["is_monday"] = is_monday.astype(np.int64)
    return out


def indicators(df, hora_entrada, stress_k, vol_win, hold_bars):
    return _compute(df, hora_entrada, stress_k, vol_win, hold_bars)


def generate_signals(df, hora_entrada, stress_k, vol_win, hold_bars):
    ind = _compute(df, hora_entrada, stress_k, vol_win, hold_bars)

    no_stress = ind["ret_week_so_far"] > ind["stress_floor"]
    is_target_friday_bar = (ind["is_friday"] == 1) & (ind["friday_pos"] == hora_entrada)
    entries = (is_target_friday_bar & no_stress).fillna(False).astype(bool)

    exit_by_holdbars = (ind["is_monday"] == 1) & (ind["monday_pos"] == hold_bars)
    exit_fallback = (
        (ind["monday_just_ended"] == 1)
        & (ind["last_monday_pos"] > 0)
        & (ind["last_monday_pos"] < hold_bars)
    )
    exits = (exit_by_holdbars | exit_fallback).fillna(False).astype(bool)

    return entries, exits