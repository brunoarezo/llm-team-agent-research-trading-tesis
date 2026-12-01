import pandas as pd

PARAM_SPACE = {
    "tail_bars": (1, 6, "int"),
    "hold_bars": (1, 4, "int"),
}

# Hora (de la vela horaria) que cierra justo en la subasta de cierre de la
# bolsa de Tokio (15:00 hora local). Es un dato fijo del calendario de la
# bolsa -no se calcula a partir de la serie de precios ni de barras futuras-
# por lo que usarlo no introduce look-ahead.
_SESSION_CLOSE_HOUR = 14


def _session_scaffold(df, tail_bars):
    idx = df.index
    session_date = pd.Series(idx.date, index=idx)

    # Nueva sesión quiere decir que la fecha de la barra actual difiere de
    # la fecha de la barra ANTERIOR: solo mira hacia atrás.
    is_new_session = session_date.ne(session_date.shift(1))
    is_new_session.iloc[0] = True
    session_id = is_new_session.cumsum()

    # Posición dentro de la sesión contando solo barras ya cerradas (la
    # actual y las anteriores de la misma sesión). cumcount no necesita
    # conocer cuántas barras traerá la sesión en el futuro.
    bar_pos = df.groupby(session_id).cumcount()

    # Apertura de la sesión: el primer registro del grupo siempre ocurrió
    # en o antes de la barra actual, así que "first" no aporta información
    # de barras futuras.
    session_open = df.groupby(session_id)["open"].transform("first")

    # Última barra completa de la sesión: se decide por el horario fijo de
    # cierre, NO comparando con la fecha de la barra siguiente (que todavía
    # no ha cerrado). Así se evita el look-ahead que tenía la versión previa.
    is_last_bar_of_session = pd.Series(idx.hour == _SESSION_CLOSE_HOUR, index=idx)

    # Barras suficientes en la sesión para medir el tramo terminal, usando
    # solo la posición causal calculada arriba.
    enough_bars = bar_pos >= tail_bars

    return bar_pos, session_open, is_last_bar_of_session, enough_bars


def indicators(df, tail_bars, hold_bars):
    bar_pos, session_open, is_last_bar_of_session, enough_bars = _session_scaffold(df, tail_bars)

    price_tail_start = df["close"].shift(tail_bars)

    tail_return = df["close"] / price_tail_start - 1.0
    head_return = price_tail_start / session_open - 1.0

    out = pd.DataFrame(index=df.index)
    out["bar_pos_in_session"] = bar_pos.astype(float)
    out["session_open"] = session_open
    out["price_tail_start"] = price_tail_start
    out["tail_return"] = tail_return
    out["head_return"] = head_return
    out["is_last_bar_of_session"] = is_last_bar_of_session.astype(float)
    out["enough_bars"] = enough_bars.astype(float)
    return out


def generate_signals(df, tail_bars, hold_bars):
    ind = indicators(df, tail_bars, hold_bars)

    valid = ind["enough_bars"].astype(bool) & ind["is_last_bar_of_session"].astype(bool)
    valid &= ind["tail_return"].notna() & ind["head_return"].notna()

    # Debilidad terminal (últimas tail_bars barras negativas) sin debilidad
    # de jornada (desde la apertura hasta el inicio del tramo terminal >= 0):
    # firma de liquidación por reloj, no por información.
    condition = (ind["tail_return"] < 0.0) & (ind["head_return"] >= 0.0)

    entries = (valid & condition).fillna(False)

    # Cierra hold_bars barras después de la entrada (primera o segunda barra
    # tras la reapertura). Es un desplazamiento hacia adelante de una señal
    # ya conocida: no usa información futura.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits