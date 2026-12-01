import numpy as np
import pandas as pd

PARAM_SPACE = {
    "pos_umbral": (0.5, 0.95, "float"),
    "vol_mult": (0.8, 3.0, "float"),
    "session_lookback": (10, 60, "int"),
}


def _session_components(df):
    """Componentes causales por sesion (dia): todos calculados con
    operaciones acumulativas hacia atras (cummax/cummin/cumsum/groupby +
    shift(1)), nunca con informacion de barras futuras."""
    session_date = pd.Index(df.index.date)
    session_id = pd.Series(pd.factorize(session_date)[0], index=df.index)

    # Primer bar de cada sesion: compara con el bar ANTERIOR (shift(1),
    # informacion pasada). Nunca se usa shift(-1) para detectar el cierre
    # de sesion; en su lugar, la condicion de cierre de la sesion previa
    # se lee con shift(1) justo en el primer bar de la sesion siguiente.
    is_session_start = session_id.ne(session_id.shift(1))
    is_session_start.iloc[0] = True

    # Acumulados DENTRO de la sesion en curso: en cada bar solo usan datos
    # de esa misma sesion hasta el bar actual (causal). En el ultimo bar
    # de la sesion coinciden con el high/low/volumen final de la sesion.
    sess_high_cum = df["high"].groupby(session_id).cummax()
    sess_low_cum = df["low"].groupby(session_id).cummin()
    sess_vol_cum = df["volume"].groupby(session_id).cumsum()

    return session_id, is_session_start, sess_high_cum, sess_low_cum, sess_vol_cum


def _range_and_volratio(df, session_lookback):
    session_id, is_session_start, sess_high_cum, sess_low_cum, sess_vol_cum = _session_components(df)

    denom = (sess_high_cum - sess_low_cum).replace(0.0, np.nan)
    range_pos = (df["close"] - sess_low_cum) / denom

    # Volumen TOTAL de cada sesion ya completa (se obtiene sumando todas
    # sus barras); solo se usa despues desplazado una sesion hacia atras,
    # de modo que para cualquier bar de la sesion k solo entran en la
    # mediana sesiones estrictamente anteriores (k-1, k-2, ...), nunca la
    # sesion k en curso ni sesiones futuras.
    session_total_vol = df["volume"].groupby(session_id).sum()
    prior_sessions_vol = session_total_vol.shift(1)
    median_prior_vol = prior_sessions_vol.rolling(
        session_lookback, min_periods=session_lookback
    ).median()

    vol_median_prev = session_id.map(median_prior_vol)
    vol_ratio = sess_vol_cum / vol_median_prev.replace(0.0, np.nan)
    vol_ratio = vol_ratio.replace([np.inf, -np.inf], np.nan)

    return session_id, is_session_start, range_pos, vol_ratio


def indicators(df, pos_umbral, vol_mult, session_lookback):
    _, _, range_pos, vol_ratio = _range_and_volratio(df, session_lookback)

    out = pd.DataFrame(index=df.index)
    out["range_pos"] = range_pos
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, pos_umbral, vol_mult, session_lookback):
    session_id, is_session_start, range_pos, vol_ratio = _range_and_volratio(df, session_lookback)

    # Condicion evaluada "al cierre de la sesion europea": se lee con
    # shift(1) exactamente en el primer bar de la sesion siguiente, es
    # decir usando el ultimo valor (ya pasado) de la sesion anterior.
    prev_range_pos = range_pos.shift(1)
    prev_vol_ratio = vol_ratio.shift(1)

    entry_condition = (prev_range_pos > pos_umbral) & (prev_vol_ratio > vol_mult)
    entries = (is_session_start & entry_condition).fillna(False)

    # Low del primer bar de la sesion de entrada (stop), propagado hacia
    # adelante solo con datos ya conocidos (ffill de valores pasados).
    entry_low_raw = pd.Series(np.where(entries, df["low"], np.nan), index=df.index)
    entry_low = entry_low_raw.ffill()

    entry_session_raw = pd.Series(np.where(entries, session_id, np.nan), index=df.index)
    entry_session = entry_session_raw.ffill()

    has_open_trade = entry_session.notna()

    # Stop intradia: el cierre cae por debajo del low del primer bar de
    # la sesion de entrada, mientras seguimos dentro de esa misma sesion.
    same_session_as_entry = has_open_trade & (session_id == entry_session)
    stop_exit = same_session_as_entry & (df["close"] < entry_low)

    # Cierre por tiempo: como no se puede anticipar (shift(-1)) cual sera
    # el ultimo bar de la sesion de entrada, el cierre "al final de la
    # sesion de entrada" se materializa, de forma causal, en el primer
    # bar de la sesion inmediatamente posterior a la de entrada (si el
    # stop no salto antes).
    time_exit = has_open_trade & is_session_start & (session_id == (entry_session + 1))

    exits = (stop_exit | time_exit).fillna(False)

    return entries, exits