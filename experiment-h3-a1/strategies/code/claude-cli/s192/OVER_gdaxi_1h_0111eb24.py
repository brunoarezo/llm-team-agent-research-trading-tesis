import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_dias": (5, 60, "int"),
    "umbral_rango": (0.5, 1.5, "float"),
    "pct_central": (0.2, 0.9, "float"),
    "hora_cierre": (14, 20, "int"),
    "hora_apertura": (5, 11, "int"),
}


def _session_stats(df, hora_cierre, hora_apertura):
    hours = df.index.hour
    session_id = df.index.normalize()
    # Las barras entre apertura y cierre pertenecen a la sesión del día en curso.
    in_session = (hours >= hora_apertura) & (hours <= hora_cierre)

    high_s = df["high"].where(in_session)
    low_s = df["low"].where(in_session)
    close_s = df["close"].where(in_session)

    grp_high = high_s.groupby(session_id).cummax()
    grp_low = low_s.groupby(session_id).cummin()

    rango_sesion = grp_high - grp_low

    return in_session, session_id, rango_sesion, close_s, grp_high, grp_low


def indicators(df, n_dias, umbral_rango, pct_central, hora_cierre, hora_apertura):
    in_session, session_id, rango_sesion, close_s, grp_high, grp_low = _session_stats(
        df, hora_cierre, hora_apertura
    )

    # Barra final declarada de la sesión: la última barra con hour == hora_cierre
    # (o la más cercana anterior si esa hora exacta no existe en la rejilla horaria).
    hours = df.index.hour
    es_barra_cierre = in_session & (hours == hora_cierre)

    # Rango final de la sesión, propagado (ffill) solo dentro del propio día,
    # tomando el valor acumulado hasta la barra de cierre.
    rango_final_dia = rango_sesion.where(es_barra_cierre)
    rango_final_dia = rango_final_dia.groupby(session_id).ffill()

    # Mediana histórica del rango final diario sobre los ultimos n_dias sesiones
    # cerradas (se calcula sobre la serie de rangos finales por dia, sin mirar
    # el dia en curso hasta que este haya cerrado).
    rango_por_dia = rango_final_dia.groupby(session_id).last()
    mediana_rango_n_dias_por_dia = rango_por_dia.shift(1).rolling(
        window=n_dias, min_periods=max(3, n_dias // 3)
    ).median()
    # Mapear de vuelta a cada barra segun su sesion (usando solo dias pasados).
    mediana_rango_n_dias = session_id.map(mediana_rango_n_dias_por_dia)
    mediana_rango_n_dias = pd.Series(mediana_rango_n_dias, index=df.index)

    # Posicion del cierre dentro del rango de la sesion en la barra de cierre.
    high_final = grp_high.where(es_barra_cierre).groupby(session_id).ffill()
    low_final = grp_low.where(es_barra_cierre).groupby(session_id).ffill()
    close_final = close_s.where(es_barra_cierre).groupby(session_id).ffill()

    rango_no_cero = rango_final_dia.replace(0, np.nan)
    pos_cierre = (close_final - low_final) / rango_no_cero

    ratio_rango = rango_final_dia / mediana_rango_n_dias.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rango_final_dia"] = rango_final_dia
    out["mediana_rango_n_dias"] = mediana_rango_n_dias
    out["ratio_rango"] = ratio_rango
    out["pos_cierre"] = pos_cierre
    out["es_barra_cierre"] = es_barra_cierre.astype(float)
    out["es_primera_barra_apertura"] = (in_session & (hours == hora_apertura)).astype(float)

    return out


def generate_signals(df, n_dias, umbral_rango, pct_central, hora_cierre, hora_apertura):
    ind = indicators(df, n_dias, umbral_rango, pct_central, hora_cierre, hora_apertura)

    lim_inf = (1.0 - pct_central) / 2.0
    lim_sup = 1.0 - lim_inf

    condicion_rango = ind["ratio_rango"] < umbral_rango
    condicion_cierre_central = (ind["pos_cierre"] >= lim_inf) & (ind["pos_cierre"] <= lim_sup)

    es_barra_cierre = ind["es_barra_cierre"] > 0.5
    es_primera_barra_apertura = ind["es_primera_barra_apertura"] > 0.5

    entries = es_barra_cierre & condicion_rango & condicion_cierre_central
    entries = entries.fillna(False)

    exits = es_primera_barra_apertura.fillna(False)

    return entries, exits