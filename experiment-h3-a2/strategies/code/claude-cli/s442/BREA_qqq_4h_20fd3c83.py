import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_lookback": (8, 36, "int"),
    "push_mult": (0.5, 2.0, "float"),
    "exit_lookback": (3, 18, "int"),
}


def _session_push_series(df):
    """
    Devuelve (session_return, session_std) alineados con df.index.

    session_return[t] = retorno de la ULTIMA sesion ya cerrada antes de la
        sesion a la que pertenece la barra t (close de esa sesion vs close
        de la sesion previa a ella). Se conoce por completo desde la
        primera barra de la sesion a la que pertenece t, por lo tanto no usa
        informacion futura respecto de t.
    session_std[t] = desviacion tipica de los retornos de sesion de las 40
        sesiones anteriores a la ultima sesion cerrada (misma logica: solo
        usa sesiones ya completadas y conocidas al momento de t).
    """
    day_key = pd.Series(df.index.normalize(), index=df.index)

    # cierre de cada sesion de calendario (se resuelve recien al cerrar esa
    # sesion; se usa mas abajo siempre desplazado una sesion hacia atras)
    daily_close = df["close"].groupby(day_key).last()
    daily_ret = daily_close.pct_change()

    # retorno de la sesion previa a la actual, ya cerrado y conocido
    prior_ret = daily_ret.shift(1)
    # desv. tipica de los 40 retornos de sesion previos a la sesion actual
    prior_std = daily_ret.rolling(40, min_periods=10).std().shift(1)

    session_return = day_key.map(prior_ret)
    session_std = day_key.map(prior_std)

    session_return.index = df.index
    session_std.index = df.index
    return session_return, session_std


def indicators(df, entry_lookback, push_mult, exit_lookback):
    close = df["close"]

    # canal de ruptura: usa solo cierres ESTRICTAMENTE anteriores a la barra
    # actual (shift(1) antes del rolling)
    channel_high = close.shift(1).rolling(window=entry_lookback, min_periods=entry_lookback).max()
    channel_low = close.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).min()

    session_return, session_std = _session_push_series(df)

    push_threshold = push_mult * session_std

    out = pd.DataFrame(
        {
            "channel_high": channel_high,
            "channel_low": channel_low,
            "session_return": session_return,
            "session_std": session_std,
            "push_threshold": push_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_lookback, push_mult, exit_lookback):
    ind = indicators(df, entry_lookback, push_mult, exit_lookback)
    close = df["close"]

    valid_push = ind["session_std"].notna() & (ind["session_std"] > 0)

    breakout_up = close > ind["channel_high"]
    push_up = valid_push & (ind["session_return"] > ind["push_threshold"])

    entries = (breakout_up & push_up).fillna(False)

    breakdown = close < ind["channel_low"]
    push_down = valid_push & (ind["session_return"] < -ind["push_threshold"])

    exits = (breakdown | push_down).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits