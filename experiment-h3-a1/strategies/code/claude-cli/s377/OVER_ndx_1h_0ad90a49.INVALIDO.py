import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_debilidad": (0.001, 0.03, "float"),   # retorno de sesion (fraccion) por debajo del cual se considera "dia debil"
    "posicion_rango": (0.1, 0.5, "float"),        # umbral de posicion dentro del rango de la sesion (0=low, 1=high)
    "sma_len": (5, 60, "int"),                    # longitud de la SMA sobre cierres diarios (sesiones) previos
    "bars_per_session": (5, 9, "int"),             # barras de 1h que forman una sesion completa (NDX ~7)
}


def _session_date(df):
    # Clave de sesion causal: solo depende de la marca temporal de la propia barra.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, umbral_debilidad, posicion_rango, sma_len, bars_per_session):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    sess = _session_date(df)
    grp = sess

    # Posicion dentro de la sesion: 0 = primera barra, se cuenta solo con barras
    # ya vistas (cumcount es estrictamente causal: cuenta ocurrencias hasta la
    # barra actual, nunca mira adelante).
    bar_pos = df.groupby(grp).cumcount()
    is_first_bar = (bar_pos == 0).astype(float)
    is_last_bar = (bar_pos == (bars_per_session - 1)).astype(float)

    # Open de la sesion actual: el primer valor del grupo es, por construccion,
    # anterior o igual en el tiempo a cualquier otra barra del mismo grupo -> causal.
    session_open = df.groupby(grp)["open"].transform("first")

    # High/low acumulados SOLO con barras ya transcurridas de la sesion actual
    # (expanding max/min dentro del grupo) -> estrictamente causal en cualquier barra.
    session_high_so_far = df.groupby(grp)["high"].cummax()
    session_low_so_far = df.groupby(grp)["low"].cummin()

    session_return = close / session_open - 1.0

    rng = (session_high_so_far - session_low_so_far).replace(0.0, np.nan)
    range_position = (close - session_low_so_far) / rng

    # Cierre diario (de la sesion) construido SOLO cuando la sesion ya terminó:
    # tomamos el close de la ultima barra observada de cada sesion mediante
    # groupby().last() sobre una serie diaria aparte, y luego la desplazamos
    # 1 posicion EN EL EJE DIARIO (shift hacia el pasado, nunca -n) de modo que
    # el valor usado en cualquier barra de la sesion D dependa unicamente de
    # sesiones estrictamente anteriores a D (D-1, D-2, ...), nunca de D misma.
    daily_close = df["close"].groupby(grp).last()
    daily_close = daily_close.sort_index()
    sma_daily_hist = daily_close.rolling(sma_len, min_periods=sma_len).mean()
    sma_daily_prev = sma_daily_hist.shift(1)  # shift positivo -> solo pasado

    sma_daily = sess.map(sma_daily_prev)

    out = pd.DataFrame(
        {
            "session_return": session_return,
            "range_position": range_position,
            "sma_daily": sma_daily,
            "is_last_bar": is_last_bar,
            "is_first_bar": is_first_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_debilidad, posicion_rango, sma_len, bars_per_session):
    ind = indicators(df, umbral_debilidad, posicion_rango, sma_len, bars_per_session)
    close = df["close"]

    is_last_bar = ind["is_last_bar"] > 0.5
    is_first_bar = ind["is_first_bar"] > 0.5

    weak_session = ind["session_return"] < -umbral_debilidad
    closed_low_in_range = ind["range_position"] < posicion_rango
    above_sma = close > ind["sma_daily"]

    entries = is_last_bar & weak_session & closed_low_in_range & above_sma
    entries = entries.fillna(False)

    exits = is_first_bar
    exits = exits.fillna(False)

    return entries, exits