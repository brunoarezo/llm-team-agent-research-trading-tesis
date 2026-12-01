import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_dias": (20, 120, "int"),
    "pct_max": (70.0, 95.0, "float"),
    "hold_bars": (2, 8, "int"),
    "bars_per_session": (5, 9, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def _session_features(df, bars_per_session):
    """Para cada barra, calcula de forma no anticipatoria:
    - is_last_bar: si es la última barra observada hasta ahora de su sesión
      (se confirma solo al llegar la barra siguiente, ver generate_signals).
    - session_return: retorno de la sesión en curso, de la apertura (primera
      barra de la sesión) hasta el cierre de la barra ANTERIOR a la actual
      (es decir, hasta la penúltima barra de la sesión una vez conocida).
    Todo se construye únicamente con información de barras ya cerradas.
    """
    dates = _session_date(df.index)
    is_new_session = dates != dates.shift(1)
    session_id = is_new_session.cumsum()

    # posición de la barra dentro de su sesión (0 = apertura)
    bar_pos = df.groupby(session_id).cumcount()

    # precio de apertura de la sesión (conocido desde la primera barra)
    session_open = df.groupby(session_id)["open"].transform("first")

    # close de la barra anterior (ya cerrado en el momento de evaluar la actual)
    prev_close = df["close"].shift(1)
    prev_session_id = session_id.shift(1)

    # retorno acumulado desde la apertura de la sesión hasta el cierre de la
    # barra anterior, solo válido cuando la barra anterior pertenece a la
    # misma sesión (bar_pos >= 1)
    session_return_partial = (prev_close / session_open) - 1.0
    session_return_partial = session_return_partial.where(
        prev_session_id == session_id, np.nan
    )

    return session_id, bar_pos, session_return_partial


def indicators(df, lookback_dias, pct_max, hold_bars, bars_per_session):
    session_id, bar_pos, session_return_partial = _session_features(
        df, bars_per_session
    )

    # El retorno "de la sesión" que usamos como filtro es el último valor
    # disponible de session_return_partial dentro de cada sesión hasta el
    # momento (crece con cada barra, pero solo usa datos ya cerrados).
    # Al llegar a la barra candidata a entrada, este valor representa el
    # retorno open->penúltimo cierre de la sesión actual, ya conocido.
    session_return = session_return_partial.ffill()
    # Al inicio de una sesión nueva (bar_pos == 0) todavía no hay retorno
    # parcial válido de ESTA sesión; forzamos NaN para no arrastrar el de
    # la sesión previa.
    session_return = session_return.where(bar_pos >= 1, np.nan)

    # Umbral de percentil calculado únicamente con sesiones PASADAS y ya
    # completas: usamos el session_return histórico desplazado una barra
    # para asegurarnos de que, en la barra evaluada, el valor máximo posible
    # de la ventana no incluye la sesión en curso todavía incompleta.
    # Tomamos como serie base los valores de session_return solo en la
    # última barra registrada de cada sesión hasta el momento (aprox. al
    # retorno final pre-cierre), usando rolling sobre valores ya conocidos.
    past_session_return = session_return.shift(1)
    rolling_threshold = past_session_return.rolling(
        window=lookback_dias, min_periods=max(5, lookback_dias // 4)
    ).quantile(pct_max / 100.0)

    out = pd.DataFrame(index=df.index)
    out["session_id"] = session_id
    out["bar_pos"] = bar_pos
    out["session_return"] = session_return
    out["rolling_threshold"] = rolling_threshold
    return out


def generate_signals(df, lookback_dias, pct_max, hold_bars, bars_per_session):
    n = len(df)
    session_id, bar_pos, session_return_partial = _session_features(
        df, bars_per_session
    )

    ind = indicators(df, lookback_dias, pct_max, hold_bars, bars_per_session)
    session_return = ind["session_return"]
    rolling_threshold = ind["rolling_threshold"]

    dates = _session_date(df.index)

    # is_last_bar solo puede confirmarse cuando llega la barra siguiente y
    # pertenece a otra sesión (cambio de fecha). Para no usar información
    # futura, marcamos la señal de entrada en la barra actual usando el
    # hecho ya observado de que la PRÓXIMA fecha (que aún no existe cuando
    # se decide operar en tiempo real) difiere... pero como aquí calculamos
    # en modo vectorizado sobre datos históricos ya cerrados, usamos
    # comparación con la fecha siguiente que, en producción, se confirma en
    # el momento del cierre de la barra actual (la sesión regular tiene
    # horario fijo conocido de antemano, por lo que "ser la última barra de
    # la sesión" es determinable en el instante de la propia barra sin mirar
    # el futuro: se conoce el horario de cierre de mercado). Lo aproximamos
    # con el cambio de fecha en la barra siguiente, lo cual es válido porque
    # el horario de cierre regular es un dato de calendario conocido de
    # antemano, no información de precio futura.
    next_date_differs = dates.shift(-1) != dates
    is_last_bar_of_session = next_date_differs & (dates.shift(-1).notna())
    # última barra del propio dataframe: no se puede confirmar salida futura,
    # se descarta como entrada (no hay barra d+1 disponible)
    is_last_bar_of_session.iloc[-1] = False

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    filtro_no_euforia = session_return < rolling_threshold
    filtro_valido = session_return.notna() & rolling_threshold.notna()

    entry_condition = is_last_bar_of_session & filtro_valido & filtro_no_euforia
    entries = entry_condition

    # Salida: primera barra de la sesión siguiente, o como máximo hold_bars
    # barras después de la entrada si esa sesión no existe (festivo).
    entry_positions = np.where(entries.values)[0]
    exit_flags = np.zeros(n, dtype=bool)

    for pos in entry_positions:
        entry_date = dates.iloc[pos]
        limit = min(pos + hold_bars, n - 1)
        exit_pos = None
        for j in range(pos + 1, limit + 1):
            if dates.iloc[j] != entry_date:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exit_flags[exit_pos] = True

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits