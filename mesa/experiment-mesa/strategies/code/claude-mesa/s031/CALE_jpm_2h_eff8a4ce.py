import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# PARAM_SPACE
# ---------------------------------------------------------------------------
PARAM_SPACE = {
    "d": (10.0, 200.0, "float"),   # bps mínimos por debajo del cierre de la última barra de la semana anterior
    "h": (1, 5, "int"),            # barras posteriores a la entrada, dentro de la misma sesión, para la salida por tiempo
    "g": (30.0, 250.0, "float"),   # objetivo de ganancia en bps para la salida anticipada
}


# ---------------------------------------------------------------------------
# Helpers internos (solo usan datos pasados o del propio momento actual)
# ---------------------------------------------------------------------------
def _session_date(df):
    """Etiqueta de sesión (fecha calendario) para cada barra."""
    idx = pd.to_datetime(df.index)
    return pd.Series(idx.date, index=df.index)


def _lag_session_value(session_date, values, agg):
    """
    Agrega `values` por sesión (agg='last'/'any') y devuelve, para cada
    fila, el valor agregado de la sesión INMEDIATAMENTE ANTERIOR (shift(1)
    sobre el eje de sesiones, nunca sobre el eje temporal de barras).

    Esto es seguro porque el valor usado en cualquier fila de la sesión
    actual proviene exclusivamente de una sesión que ya terminó por
    completo antes de que la sesión actual empezara: no se usa ninguna
    barra posterior a la barra actual, solo barras estrictamente
    anteriores en el calendario.
    """
    grp = values.groupby(session_date)
    if agg == "last":
        per_session = grp.last()
    elif agg == "any":
        per_session = grp.any()
    else:
        raise ValueError(agg)
    per_session_lagged = per_session.shift(1)  # shift de SESIONES (pasado), no de barras futuras
    return session_date.map(per_session_lagged)


# ---------------------------------------------------------------------------
# indicators
# ---------------------------------------------------------------------------
def indicators(df, d, h, g):
    idx = pd.to_datetime(df.index)
    close = df["close"]

    session_date = _session_date(df)
    weekday = pd.Series(idx.weekday, index=df.index)   # 0=lunes ... 4=viernes
    hour = pd.Series(idx.hour, index=df.index)

    # Posición de la barra dentro de su sesión: cumcount solo cuenta filas
    # anteriores del mismo grupo -> es causal, no requiere conocer el
    # tamaño final de la sesión.
    bar_pos = session_date.groupby(session_date).cumcount()

    # Primera barra de cada sesión (comparación con la barra ANTERIOR, causal)
    new_day = session_date.ne(session_date.shift(1))
    new_day.iloc[0] = True

    # Ancla: cierre de la ÚLTIMA barra de la ÚLTIMA sesión de cotización
    # anterior (cualquiera que sea ese día -> robusto a festivos / cierres
    # anticipados). Se obtiene exclusivamente de sesiones pasadas.
    anchor_close = _lag_session_value(session_date, close, "last")

    gap_bps = (close - anchor_close) / anchor_close * 10000.0

    is_first_bar = bar_pos.eq(0)
    is_mon_tue_wed = weekday.isin([0, 1, 2])
    not_midnight = hour.ne(0)

    raw_entry = (
        is_first_bar
        & is_mon_tue_wed
        & not_midnight
        & anchor_close.notna()
        & gap_bps.le(-d)
    ).fillna(False)

    # Precio de entrada, propagado (ffill, solo pasado) dentro de la misma sesión
    entry_price_at_entry = close.where(raw_entry)
    entry_price_ffill = entry_price_at_entry.groupby(session_date).ffill()

    entry_pos_at_entry = bar_pos.where(raw_entry)
    entry_pos_ffill = entry_pos_at_entry.groupby(session_date).ffill()

    target_pos = entry_pos_ffill + h
    tp_level = entry_price_ffill * (1.0 + g / 10000.0)

    out = pd.DataFrame(index=df.index)
    out["gap_bps"] = gap_bps
    out["anchor_close"] = anchor_close
    out["bar_pos"] = bar_pos.astype(float)
    out["weekday"] = weekday.astype(float)
    out["entry_price_ffill"] = entry_price_ffill
    out["tp_level"] = tp_level
    out["target_pos"] = target_pos
    return out


# ---------------------------------------------------------------------------
# generate_signals
# ---------------------------------------------------------------------------
def generate_signals(df, d, h, g):
    idx = pd.to_datetime(df.index)
    close = df["close"]

    session_date = _session_date(df)
    weekday = pd.Series(idx.weekday, index=df.index)
    hour = pd.Series(idx.hour, index=df.index)

    bar_pos = session_date.groupby(session_date).cumcount()
    new_day = session_date.ne(session_date.shift(1))
    new_day.iloc[0] = True

    anchor_close = _lag_session_value(session_date, close, "last")
    gap_bps = (close - anchor_close) / anchor_close * 10000.0

    is_first_bar = bar_pos.eq(0)
    is_mon_tue_wed = weekday.isin([0, 1, 2])
    not_midnight = hour.ne(0)

    entries = (
        is_first_bar
        & is_mon_tue_wed
        & not_midnight
        & anchor_close.notna()
        & gap_bps.le(-d)
    ).fillna(False)

    # --- construcción causal de la salida -----------------------------
    entry_price_at_entry = close.where(entries)
    entry_price_ffill = entry_price_at_entry.groupby(session_date).ffill()

    entry_pos_at_entry = bar_pos.where(entries)
    entry_pos_ffill = entry_pos_at_entry.groupby(session_date).ffill()

    has_open = entry_price_ffill.notna() & bar_pos.gt(entry_pos_ffill.fillna(-1)) & not_midnight

    target_pos = entry_pos_ffill + h
    exit_by_time = has_open & bar_pos.eq(target_pos)

    tp_level = entry_price_ffill * (1.0 + g / 10000.0)
    exit_by_tp = has_open & close.ge(tp_level)

    exit_raw = (exit_by_time | exit_by_tp) & has_open
    # cuenta de salidas ya ocurridas ANTES de la barra actual dentro de la
    # misma sesión (cumsum es causal: usa solo filas hasta la actual)
    prior_exit_count = exit_raw.groupby(session_date).cumsum() - exit_raw.astype(int)
    first_exit = (exit_raw & prior_exit_count.eq(0)).fillna(False)

    # --- red de seguridad: jamás tenencia nocturna ---------------------
    # Si una sesión tuvo entrada pero, por ser una media sesión (festivo /
    # cierre anticipado), nunca llegó a cumplirse la salida por tiempo ni
    # por objetivo, se fuerza el cierre en la primera barra de la sesión
    # SIGUIENTE. Esto usa exclusivamente hechos ya completados de la
    # sesión anterior (agregados y luego retrasados un paso de sesión,
    # igual que el ancla), nunca información de barras futuras respecto
    # de la barra en la que se evalúa la señal.
    exits_so_far_in_session = first_exit.groupby(session_date).cumsum()
    prev_had_entry = _lag_session_value(session_date, entries, "any").fillna(False)
    prev_exit_total = _lag_session_value(session_date, exits_so_far_in_session, "last").fillna(0)

    forced_exit = (new_day & prev_had_entry & prev_exit_total.eq(0) & not_midnight).fillna(False)

    exits = (first_exit | forced_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits