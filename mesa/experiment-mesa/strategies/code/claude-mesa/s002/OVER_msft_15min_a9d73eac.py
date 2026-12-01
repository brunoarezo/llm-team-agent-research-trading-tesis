import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# PRIMA NOCTURNA MSFT - grilla recentrada, tenencia acotada [1,2,4,6] barras
# ---------------------------------------------------------------------------

BARRAS_SESION_COMPLETA = 26  # sesion NY 9:30-16:00 en 15min

PARAM_SPACE = {
    "umbral_sigma": (0.05, 1.2, "float"),
    "pos_cierre_max": (0.15, 0.65, "float"),
    "vent_sigma": (8, 45, "int"),
    "salida_barras": (1, 10, "int"),
}


def _session_structure(df):
    """Construye claves de sesion y posiciones relativas sin usar datos futuros."""
    session_key = pd.Series(df.index.date, index=df.index)
    session_order = session_key.astype("category").cat.codes  # orden cronologico 0..N-1

    pos_start = session_key.groupby(session_key).cumcount()
    size = session_key.groupby(session_key).transform("size")
    pos_end = size - 1 - pos_start  # 0 = ultima barra de la sesion
    full_session = size == BARRAS_SESION_COMPLETA

    return session_key, session_order, pos_start, pos_end, full_session


def _r_ses_pos_cierre(df, session_key):
    """r_ses y pos_cierre evaluados en la barra -2, usando solo barras 0..-2."""
    close_first = df["close"].groupby(session_key).transform("first")
    low_cummin = df["low"].groupby(session_key).cummin()
    high_cummax = df["high"].groupby(session_key).cummax()

    r_ses = df["close"] / close_first - 1.0
    rango = high_cummax - low_cummin
    pos_cierre = (df["close"] - low_cummin) / rango.replace(0.0, np.nan)
    return r_ses, pos_cierre


def indicators(df, umbral_sigma, pos_cierre_max, vent_sigma, salida_barras):
    session_key, session_order, pos_start, pos_end, full_session = _session_structure(df)
    r_ses_raw, pos_cierre_raw = _r_ses_pos_cierre(df, session_key)

    # Decision tomada al cerrar la barra -2 (pos_end == 1) de una sesion completa.
    es_decision = full_session & (pos_end == 1)

    r_ses_decision = r_ses_raw.where(es_decision)
    pos_cierre_decision = pos_cierre_raw.where(es_decision)

    # Serie por sesion (una entrada por sesion completa) para la ventana de sigma.
    r_ses_por_sesion = r_ses_decision.dropna()
    sigma_por_sesion = (
        r_ses_por_sesion.groupby(session_key.loc[r_ses_por_sesion.index])
        .first()
    )
    sigma_rolling = sigma_por_sesion.rolling(
        window=int(vent_sigma), min_periods=int(vent_sigma)
    ).std()

    sigma_map = sigma_rolling.to_dict()
    sigma_ses_decision = session_key.loc[r_ses_por_sesion.index].map(sigma_map)
    sigma_ses_decision = sigma_ses_decision.reindex(df.index)

    # Los valores de decision (tomados en pos_end==1) se trasladan una barra
    # adelante, a la barra -1 (pos_end==0), que es donde se puede operar.
    r_ses = r_ses_decision.shift(1)
    pos_cierre = pos_cierre_decision.shift(1)
    sigma_ses = sigma_ses_decision.shift(1)

    umbral_nivel = -float(umbral_sigma) * sigma_ses

    out = pd.DataFrame(
        {
            "r_ses": r_ses,
            "pos_cierre": pos_cierre,
            "sigma_ses": sigma_ses,
            "umbral_nivel": umbral_nivel,
            "pos_cierre_max": float(pos_cierre_max),
            "salida_barras": float(salida_barras),
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_sigma, pos_cierre_max, vent_sigma, salida_barras):
    session_key, session_order, pos_start, pos_end, full_session = _session_structure(df)
    ind = indicators(df, umbral_sigma, pos_cierre_max, vent_sigma, salida_barras)

    es_ultima_barra = full_session & (pos_end == 0)

    condicion_caida = ind["r_ses"] <= (-float(umbral_sigma) * ind["sigma_ses"])
    condicion_posicion = ind["pos_cierre"] <= float(pos_cierre_max)
    sigma_valida = ind["sigma_ses"].notna()

    entries_raw = es_ultima_barra & sigma_valida & condicion_caida & condicion_posicion

    exits = pd.Series(False, index=df.index)
    entries = pd.Series(False, index=df.index)

    salida_barras_int = max(1, int(salida_barras))

    # Para cada sesion (en orden cronologico) guardamos la barra objetivo de
    # salida: la posicion (salida_barras-1) contada desde el inicio, o la
    # ultima barra de esa sesion si tiene menos barras.
    exit_target_by_session = {}
    for ses_ord, idx_grupo in df.index.groupby(session_order).items():
        n = len(idx_grupo)
        objetivo = min(salida_barras_int - 1, n - 1)
        exit_target_by_session[ses_ord] = idx_grupo[objetivo]

    max_session_order = session_order.max()

    entry_idx = df.index[entries_raw]
    for ts in entry_idx:
        ses_ord_entrada = session_order.loc[ts]
        ses_ord_siguiente = ses_ord_entrada + 1
        if ses_ord_siguiente > max_session_order:
            # No hay sesion futura disponible en los datos: no se puede
            # calcular la salida, se descarta esta entrada.
            continue
        objetivo_ts = exit_target_by_session.get(ses_ord_siguiente)
        if objetivo_ts is None:
            continue
        entries.loc[ts] = True
        exits.loc[objetivo_ts] = True

    return entries, exits