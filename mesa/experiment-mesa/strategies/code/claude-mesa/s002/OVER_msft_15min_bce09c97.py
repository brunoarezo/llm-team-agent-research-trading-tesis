import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima nocturna de presion vendedora de cierre en MSFT
#
# Sesion de contado 15min = 26 barras. La barra penultima de la sesion esta
# en posicion 24 (0-indexada) y la ultima en posicion 25. Estas posiciones
# se fijan como constantes estructurales (no como parametro libre) porque
# son la unica forma de identificar "penultima"/"ultima" barra SIN mirar al
# futuro: contar desde el INICIO de la sesion con cumcount() solo usa barras
# ya vistas (pasado+presente). Contar desde el final (indices negativos)
# exige conocer cuantas barras tendra la sesion ANTES de que termine, lo que
# es informacion futura. Con esta convencion, una sesion de cierre anticipado
# (menos de 26 barras) nunca alcanza la posicion 24/25: el filtro "exigir 26
# barras" queda logrado de forma automatica y causal, sin tener que detectar
# el tamanio de la sesion de antemano.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "umbral_sigma": (0.05, 1.0, "float"),
    "pos_cierre_max": (0.2, 0.6, "float"),
    "vent_sigma": (20, 120, "int"),
    "salida_barras": (2, 20, "int"),
}

_POS_PENULTIMA = 24
_POS_ULTIMA = 25


def _session_frame(df, vent_sigma):
    idx = df.index
    grouper = pd.Series(idx.normalize(), index=idx)

    # Posicion dentro de la sesion contada desde el INICIO (0,1,2,...).
    # cumcount() solo usa barras ya cerradas de esa misma fecha: causal.
    pos = df.groupby(grouper).cumcount()

    # close de la primera barra de la sesion (siempre pasado o presente
    # respecto de cualquier barra posterior del mismo dia): causal.
    close_open = df.groupby(grouper)["close"].transform("first")

    # Maximo/minimo acumulados desde el inicio de la sesion hasta la barra
    # actual (cummax/cummin de grupo): nunca miran barras futuras.
    run_high = df.groupby(grouper)["high"].cummax()
    run_low = df.groupby(grouper)["low"].cummin()

    # Primera barra de cada sesion: compara con la barra ANTERIOR (shift(1),
    # hacia atras en el tiempo), nunca con la siguiente.
    new_session = grouper.ne(grouper.shift(1))
    session_id = new_session.cumsum()

    # Retorno intradia "hasta ahora" (continuo, causal en toda barra).
    r_running = df["close"] / close_open - 1.0

    # Posicion dentro del rango "hasta ahora" (continuo, causal en toda barra).
    rng = run_high - run_low
    rng_safe = rng.where(rng > 0)
    pos_rango = (df["close"] - run_low) / rng_safe

    # Valor de la sesion tomado exactamente en la barra penultima (posicion
    # 24): es el r_ses / pos_cierre oficiales de la idea, fijados con datos
    # que ya estan cerrados en ese instante.
    is_decision = pos.eq(_POS_PENULTIMA)
    r_ses_day = r_running.where(is_decision)

    # Un valor por fecha (NaN si esa sesion nunca llego a la barra 24).
    day_r = r_ses_day.groupby(grouper).first()

    # sigma de las ultimas vent_sigma SESIONES completas, excluyendo la
    # sesion actual (shift(1) a nivel de sesion -> solo sesiones pasadas).
    day_sigma = day_r.rolling(vent_sigma, min_periods=vent_sigma).std()
    day_sigma_prev = day_sigma.shift(1)

    sigma_ses = grouper.map(day_sigma_prev)

    return pos, session_id, r_running, pos_rango, sigma_ses, is_decision, new_session


def indicators(df, umbral_sigma, pos_cierre_max, vent_sigma, salida_barras):
    pos, session_id, r_running, pos_rango, sigma_ses, is_decision, new_session = _session_frame(
        df, vent_sigma
    )

    r_ses_decision = r_running.where(is_decision).shift(1)
    pos_rango_decision = pos_rango.where(is_decision).shift(1)

    out = pd.DataFrame(index=df.index)
    out["pos_sesion"] = pos
    out["r_running"] = r_running
    out["pos_rango_running"] = pos_rango
    out["sigma_ses"] = sigma_ses
    out["r_ses_decision"] = r_ses_decision
    out["pos_rango_decision"] = pos_rango_decision
    return out


def generate_signals(df, umbral_sigma, pos_cierre_max, vent_sigma, salida_barras):
    pos, session_id, r_running, pos_rango, sigma_ses, is_decision, new_session = _session_frame(
        df, vent_sigma
    )

    # El valor calculado en la barra penultima (pos 24) se traslada a la
    # barra siguiente (pos 25) con shift(1): son filas CONSECUTIVAS del
    # mismo dataframe, mirar una fila atras nunca usa datos futuros.
    r_ses_entry = r_running.where(is_decision).shift(1)
    pos_rango_entry = pos_rango.where(is_decision).shift(1)

    cond_caida = r_ses_entry <= (-umbral_sigma * sigma_ses)
    cond_pos = pos_rango_entry <= pos_cierre_max

    is_entry_bar = pos.eq(_POS_ULTIMA)

    entries = is_entry_bar & cond_caida.fillna(False) & cond_pos.fillna(False)
    entries = entries.fillna(False)

    # Salida: barra numero salida_barras (1-indexada) de la sesion siguiente
    # a la entrada. Como respaldo causal para sesiones cortas (que nunca
    # alcanzarian esa posicion), se fuerza el cierre en la primera barra de
    # la sesion subsiguiente: esto no requiere conocer por adelantado cuantas
    # barras tendra la sesion siguiente, solo contar sesiones ya transcurridas.
    entry_by_session = entries.groupby(session_id).max()

    target_pos = salida_barras - 1

    prev_lookup = (session_id - 1).to_numpy()
    prev2_lookup = (session_id - 2).to_numpy()

    prev_vals = entry_by_session.reindex(prev_lookup).to_numpy()
    prev2_vals = entry_by_session.reindex(prev2_lookup).to_numpy()

    prev_session_entry = pd.Series(prev_vals, index=df.index).fillna(False).astype(bool)
    prev2_session_entry = pd.Series(prev2_vals, index=df.index).fillna(False).astype(bool)

    primary_exit = pos.eq(target_pos) & prev_session_entry
    fallback_exit = new_session & prev2_session_entry

    exits = (primary_exit | fallback_exit).fillna(False)

    return entries, exits