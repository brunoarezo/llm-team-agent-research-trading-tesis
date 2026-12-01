import pandas as pd
import numpy as np

PARAM_SPACE = {
    "p": (1, 6, "int"),               # barras que forman el rango de apertura (OR)
    "q": (0.3, 3.0, "float"),         # ancho máximo del OR permitido, en múltiplos de ATR de sesión
    "n_atr": (5, 30, "int"),          # nº de sesiones previas usadas para el ATR de sesión
    "stop_mult": (0.1, 0.9, "float"), # fracción del ancho del OR usada como stop
    "session_bars": (6, 20, "int"),   # nº de barras por sesión, usado para forzar el cierre EOD
}


def _session_key(df):
    # Clave de sesión: fecha (normalizada) de cada barra. Solo usa la marca de tiempo
    # de la propia barra, nunca información de barras futuras.
    return pd.Series(df.index.normalize(), index=df.index)


def _compute(df, p, q, n_atr, stop_mult, session_bars):
    session_date = _session_key(df)

    # Nº de barra dentro de la sesión (0-indexado). Causal: cumcount solo mira
    # barras pasadas y la actual dentro de cada grupo.
    bar_num = df.groupby(session_date).cumcount()

    # High/low acumulados dentro de la sesión (causales, expanding dentro del grupo).
    run_high = df.groupby(session_date)["high"].cummax()
    run_low = df.groupby(session_date)["low"].cummin()

    # El rango de apertura queda fijado en cuanto se completa la barra p-1 y a
    # partir de ahí se propaga hacia adelante SOLO dentro de la misma sesión
    # (ffill), nunca hacia atrás ni usando barras posteriores.
    or_complete_mask = bar_num == (p - 1)
    or_high_point = run_high.where(or_complete_mask)
    or_low_point = run_low.where(or_complete_mask)
    or_high = or_high_point.groupby(session_date).ffill()
    or_low = or_low_point.groupby(session_date).ffill()
    or_width = or_high - or_low

    # Rango completo de cada sesión YA CERRADA (esto usa toda la sesión, pero
    # solo se emplea como dato histórico de sesiones pasadas: se desplaza una
    # sesión completa antes de aplicarse a la sesión actual, ver más abajo).
    session_full_range = df.groupby(session_date).apply(
        lambda g: g["high"].max() - g["low"].min()
    )

    # ATR "diario" aproximado: media móvil del rango de las n_atr sesiones
    # previas, desplazada una sesión (shift(1)) para que el valor asignado a
    # la sesión d solo dependa de sesiones estrictamente anteriores a d.
    atr_by_session = session_full_range.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    # Se mapea el ATR (indexado por sesión) a cada barra según su sesión.
    # Como atr_by_session[d] solo usa sesiones < d, este valor ya es conocido
    # antes de que empiece la sesión d: no hay fuga de información.
    atr = session_date.map(atr_by_session)

    stop_level = or_high - stop_mult * or_width

    out = pd.DataFrame(index=df.index)
    out["session_date"] = session_date
    out["bar_num"] = bar_num
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_width"] = or_width
    out["atr_session"] = atr
    out["stop_level"] = stop_level
    return out


def indicators(df, p, q, n_atr, stop_mult, session_bars):
    ind = _compute(df, p, q, n_atr, stop_mult, session_bars)
    return ind[["bar_num", "or_high", "or_low", "or_width", "atr_session", "stop_level"]]


def generate_signals(df, p, q, n_atr, stop_mult, session_bars):
    ind = _compute(df, p, q, n_atr, stop_mult, session_bars)
    session_date = ind["session_date"]
    bar_num = ind["bar_num"]
    or_high = ind["or_high"]
    or_width = ind["or_width"]
    atr = ind["atr_session"]
    stop_level = ind["stop_level"]

    or_ready = bar_num >= p  # el OR ya está formado (barra posterior a la p-ésima)

    raw_signal = (
        or_ready
        & (df["close"] > or_high)
        & (or_width < q * atr)
    ).fillna(False)

    # Máximo una entrada por sesión: solo la primera barra en la que se
    # cumple la condición dentro de cada sesión.
    entry_rank = raw_signal.groupby(session_date).cumsum()
    entries = (raw_signal & (entry_rank == 1)).fillna(False)

    exit_stop = (df["close"] < stop_level).fillna(False)
    exit_session_end = (bar_num >= (session_bars - 1)).fillna(False)
    exits = (exit_stop | exit_session_end).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits