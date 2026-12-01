import pandas as pd
import numpy as np
import math

# --- Contrato de parámetros -------------------------------------------------
# ventana:         nº de sesiones de Nueva York PREVIAS y cerradas usadas para
#                   medir la volatilidad típica del spread AUD-NZD.
# umbral_entrada:  nº de desviaciones típicas de divergencia de sesión para
#                   considerar que hubo desacople de ejecución (sin flujo local).
# umbral_salida:   margen (en desviaciones típicas) de reversión intradía del
#                   spread desde la entrada que dispara la salida anticipada.
PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
}


def _session_divergence(df_a, df_b, idx, ventana):
    """Divergencia por sesión de Nueva York (13:00-21:00 UTC): retorno de la
    pata A menos retorno de la pata B, medidos entre el open de la barra de
    las 13:00 UTC y el close de la barra de las 20:00 UTC (que cierra a las
    21:00 UTC, fin de la sesión). Todo dato usado en la sesión del día D
    pertenece exclusivamente al día D: no hay mezcla de sesiones."""
    hour = idx.hour
    day = idx.normalize()

    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    open_a = df_a.loc[idx, "open"]
    open_b = df_b.loc[idx, "open"]

    mask_open = hour == 13
    mask_close = hour == 20

    open_a_sess = pd.Series(open_a.values[mask_open], index=day[mask_open])
    open_b_sess = pd.Series(open_b.values[mask_open], index=day[mask_open])
    close_a_sess = pd.Series(close_a.values[mask_close], index=day[mask_close])
    close_b_sess = pd.Series(close_b.values[mask_close], index=day[mask_close])

    sess_days = open_a_sess.index.intersection(open_b_sess.index)
    sess_days = sess_days.intersection(close_a_sess.index)
    sess_days = sess_days.intersection(close_b_sess.index)
    sess_days = sess_days.sort_values()

    r_a = close_a_sess.loc[sess_days] / open_a_sess.loc[sess_days] - 1.0
    r_b = close_b_sess.loc[sess_days] / open_b_sess.loc[sess_days] - 1.0
    d = r_a - r_b

    # Desviación típica sobre las 'ventana' sesiones PREVIAS y cerradas
    # (shift(1) excluye la sesión actual: nunca se usa su propio valor).
    d_std = d.rolling(ventana).std().shift(1)
    d_norm = d / d_std
    return d, d_std, d_norm


def _ffill_known_at(series_by_day, known_hour, idx):
    """Traslada una serie con un valor por sesión (indexada a medianoche) a
    la escala horaria de idx, propagando cada valor SOLO a partir de la hora
    UTC en la que realmente se conoció (known_hour del mismo día). Es un
    forward-fill causal: nunca asigna un valor a una barra anterior a la hora
    en que ese valor existió."""
    known_index = series_by_day.index + pd.Timedelta(hours=known_hour)
    known = pd.Series(series_by_day.values, index=known_index).sort_index()
    combined_index = known.index.union(idx)
    filled = known.reindex(combined_index).ffill()
    return filled.reindex(idx)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida):
    idx = df_a.index.intersection(df_b.index).sort_values()

    d, d_std, d_norm = _session_divergence(df_a, df_b, idx, ventana)

    # Disponibles a partir de las 21:00 UTC del día en que cierra la sesión.
    d_h = _ffill_known_at(d, 21, idx)
    d_std_h = _ffill_known_at(d_std, 21, idx)
    d_norm_h = _ffill_known_at(d_norm, 21, idx)

    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    hours = pd.Series(idx.hour, index=idx)

    # Cada barra de las 22:00 UTC ancla un nuevo periodo de operación. Dentro
    # de cada periodo, el spread acumulado desde su propio inicio (causal:
    # 'first' es siempre una barra igual o anterior a la actual) mide cuánto
    # ha revertido ya la divergencia que motivó la entrada.
    trade_period_id = (hours == 22).astype(int).cumsum()
    first_a = close_a.groupby(trade_period_id).transform("first")
    first_b = close_b.groupby(trade_period_id).transform("first")
    cum_ret_a = close_a / first_a - 1.0
    cum_ret_b = close_b / first_b - 1.0
    cum_diff = cum_ret_a - cum_ret_b
    cum_diff_norm = cum_diff / d_std_h.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "d_sesion": d_h,
            "d_std_sesion": d_std_h,
            "d_norm_sesion": d_norm_h,
            "cum_diff_entrada": cum_diff,
            "cum_diff_norm": cum_diff_norm,
        },
        index=idx,
    )
    return out.reindex(df_a.index)


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida):
    idx = df_a.index.intersection(df_b.index).sort_values()
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida).reindex(idx)

    hours = pd.Series(idx.hour, index=idx)
    d_norm = ind["d_norm_sesion"]
    cum_diff_norm = ind["cum_diff_norm"]

    is_entry_hour = hours == 22          # apertura tras sesión NY cerrada
    is_time_exit_hour = hours == 6       # fin de sesión Asia-Pacífico

    # Spread barato (AUD vendido sin flujo local) -> largo audusd / corto nzdusd
    entradas_largo = (is_entry_hour & (d_norm < -umbral_entrada)).fillna(False)
    # Spread caro -> corto audusd / largo nzdusd
    entradas_corto = (is_entry_hour & (d_norm > umbral_entrada)).fillna(False)

    # Salida por tiempo al cierre de la sesión Asia-Pacífico.
    salida_tiempo_largo = is_time_exit_hour & (d_norm < 0)
    salida_tiempo_corto = is_time_exit_hour & (d_norm > 0)

    # Salida anticipada: el spread ya revirtió (con margen umbral_salida)
    # respecto a la dirección que motivó la entrada.
    salida_anticipada_largo = (d_norm < 0) & (cum_diff_norm >= umbral_salida)
    salida_anticipada_corto = (d_norm > 0) & (cum_diff_norm <= -umbral_salida)

    salidas_largo = (salida_tiempo_largo | salida_anticipada_largo).fillna(False)
    salidas_corto = (salida_tiempo_corto | salida_anticipada_corto).fillna(False)

    # Exclusividad estricta entre las cuatro señales en la misma barra.
    entradas_corto = entradas_corto & ~entradas_largo
    salidas_corto = salidas_corto & ~salidas_largo
    salidas_largo = salidas_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo & ~entradas_corto

    return (
        entradas_largo.reindex(df_a.index).fillna(False),
        salidas_largo.reindex(df_a.index).fillna(False),
        entradas_corto.reindex(df_a.index).fillna(False),
        salidas_corto.reindex(df_a.index).fillna(False),
    )