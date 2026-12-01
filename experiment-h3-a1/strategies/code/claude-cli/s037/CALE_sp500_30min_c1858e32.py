import numpy as np
import pandas as pd

PARAM_SPACE = {
    "intraday_thr": (-0.02, 0.01, "float"),
    "dow_exclude": (0, 4, "int"),
}


def _session_masks(df):
    # Horarios fijos y conocidos de antemano (calendario de mercado), no
    # datos futuros: identifican la barra de apertura (9:30) y la última
    # barra regular antes del cierre de contado (15:30-16:00 ET).
    hour = df.index.hour
    minute = df.index.minute
    session_open = pd.Series((hour == 9) & (minute == 30), index=df.index)
    session_close = pd.Series((hour == 15) & (minute == 30), index=df.index)
    return session_open, session_close


def indicators(df, intraday_thr, dow_exclude):
    session_open, session_close = _session_masks(df)

    date_key = df.index.normalize()

    # Precio de apertura de la sesión de contado del día: se fija en la
    # barra de las 9:30 y se propaga hacia adelante SOLO dentro del mismo
    # día (ffill), usando exclusivamente información ya conocida.
    open_at_session = df["open"].where(session_open)
    day_open = open_at_session.groupby(date_key).ffill()

    # Retorno intradía = close de la barra actual / open de apertura - 1.
    # Es informativo en cualquier barra, pero solo se usa para decidir en
    # la barra de cierre (15:30), donde close_actual = close de la sesión.
    intraday_ret = df["close"] / day_open - 1.0

    weekday = pd.Series(df.index.weekday, index=df.index).astype(float)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["intraday_ret"] = intraday_ret
    out["weekday"] = weekday
    out["session_open"] = session_open.astype(float)
    out["session_close"] = session_close.astype(float)
    return out


def generate_signals(df, intraday_thr, dow_exclude):
    ind = indicators(df, intraday_thr, dow_exclude)

    dow_excl = int(round(dow_exclude))

    is_close_bar = ind["session_close"] > 0.5
    is_open_bar = ind["session_open"] > 0.5

    # Condición de entrada: sesión intradía débil (retorno open->close por
    # debajo del umbral) y que el día no sea el día de semana excluido
    # (día "desfavorable" para la prima nocturna, p. ej. viernes por el
    # riesgo distinto del hueco de fin de semana).
    weak_day = ind["intraday_ret"] < intraday_thr
    favorable_dow = ind["weekday"].round().astype(int) != dow_excl
    has_valid_open = ind["day_open"].notna()

    entries = is_close_bar & weak_day & favorable_dow & has_valid_open

    # Salida fija de una sola noche: primera barra tras la apertura del día
    # siguiente, sin excepciones ni condiciones adicionales.
    exits = is_open_bar

    entries = entries.fillna(False)
    exits = exits.fillna(False)
    return entries, exits