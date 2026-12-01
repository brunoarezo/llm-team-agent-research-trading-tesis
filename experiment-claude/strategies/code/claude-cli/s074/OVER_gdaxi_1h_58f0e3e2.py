import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (14, 20, "int"),
    "rango_mult": (0.3, 1.5, "float"),
    "n_rango": (5, 40, "int"),
    "hold_bars": (1, 10, "int"),
    "max_bars": (5, 40, "int"),
}


def _sesiones(df, hora_cierre):
    """Construye la estructura de sesiones diarias sin usar información futura.

    - is_close_bar: barra que cierra a la hora declarada (última barra de la
      sesión de contado europea).
    - sess: identificador de sesion, se incrementa en la primera barra de
      cada dia nuevo (cumsum de una marca de cambio de dia, solo mira hacia
      atras via shift(1)).
    - bar_in_session: posicion (1-indexada) de la barra dentro de su sesion,
      calculada con cumcount (solo usa filas pasadas del propio grupo).
    """
    dates = pd.Series(df.index.normalize(), index=df.index)
    dates_prev = dates.shift(1)
    is_reopen = dates.ne(dates_prev)
    if len(is_reopen) > 0:
        is_reopen.iloc[0] = False

    sess = is_reopen.cumsum().astype(int)
    bar_in_session = sess.groupby(sess).cumcount() + 1

    hours = pd.Series(df.index.hour, index=df.index)
    is_close_bar = hours.eq(int(hora_cierre))

    return sess, bar_in_session, is_close_bar


def indicators(df, hora_cierre, rango_mult, n_rango, hold_bars, max_bars):
    sess, bar_in_session, is_close_bar = _sesiones(df, hora_cierre)

    # Rango verdadero de la sesion en curso, calculado de forma expandida
    # (solo con las barras ya vistas de esa sesion): en la barra de cierre
    # este valor coincide exactamente con el rango total de la sesion ya
    # finalizada.
    day_high = df.groupby(sess)["high"].cummax()
    day_low = df.groupby(sess)["low"].cummin()
    session_range = day_high - day_low

    # Valor del rango de sesion SOLO en las barras de cierre (NaN en el resto).
    closed_range = session_range.where(is_close_bar)
    close_values = closed_range.dropna()

    # Media de las n_rango sesiones PREVIAS a la actual: shift(1) excluye el
    # valor de la sesion que se acaba de cerrar antes de promediar, de modo
    # que la media nunca incorpora la propia sesion que se está evaluando.
    avg_prev_at_close = (
        close_values.shift(1).rolling(window=int(n_rango), min_periods=int(n_rango)).mean()
    )

    # Se reindexa al indice completo y se propaga hacia adelante (ffill):
    # cada barra "hereda" la ultima media de sesiones previas conocida en ese
    # instante, nunca una calculada con datos posteriores.
    avg_range_prev_sessions = avg_prev_at_close.reindex(df.index).ffill()

    denom = avg_range_prev_sessions.replace(0.0, np.nan)
    range_ratio = session_range / denom

    out = pd.DataFrame(index=df.index)
    out["session_range"] = session_range
    out["avg_range_prev_sessions"] = avg_range_prev_sessions
    out["range_ratio"] = range_ratio
    out["is_close_bar"] = is_close_bar.astype(int)
    out["sess"] = sess
    out["bar_in_session"] = bar_in_session
    return out


def generate_signals(df, hora_cierre, rango_mult, n_rango, hold_bars, max_bars):
    ind = indicators(df, hora_cierre, rango_mult, n_rango, hold_bars, max_bars)

    is_close_bar = ind["is_close_bar"].astype(bool)
    sess = ind["sess"]
    bar_in_session = ind["bar_in_session"]
    session_range = ind["session_range"]
    avg_range_prev_sessions = ind["avg_range_prev_sessions"]

    has_history = avg_range_prev_sessions.notna()
    entries = is_close_bar & has_history & session_range.lt(rango_mult * avg_range_prev_sessions)
    entries = entries.fillna(False)

    # Para cada sesion, ¿hubo entrada en su barra de cierre? (agregado hacia
    # atras, sin mirar el futuro respecto de esa propia sesion).
    entry_by_session = entries.groupby(sess).any()

    # Cada barra consulta si la sesion INMEDIATAMENTE ANTERIOR (siempre en el
    # pasado respecto de la barra actual) tuvo una entrada en su cierre.
    prev_session = sess - 1
    had_entry_prev_session = prev_session.map(entry_by_session).fillna(False).astype(bool)

    # Salida natural: hold_bars-esima barra (contando la reapertura como la
    # barra numero 1) de la sesion siguiente a aquella en la que se entro.
    exits_natural = had_entry_prev_session & bar_in_session.eq(int(hold_bars))

    # Salida forzada: si transcurren mas de max_bars barras desde la entrada
    # sin que se complete la salida natural (festivo/hueco largo hasta la
    # reapertura). shift(max_bars) es un desplazamiento positivo (retraso) de
    # una señal ya conocida en el pasado, no usa informacion futura.
    forced_exit = entries.shift(int(max_bars), fill_value=False)

    exits = (exits_natural | forced_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits