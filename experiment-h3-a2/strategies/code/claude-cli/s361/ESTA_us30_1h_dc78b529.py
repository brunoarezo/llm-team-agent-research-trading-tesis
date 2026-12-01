import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),          # 0=lunes ... 4=viernes
    "umbral_debilidad": (-0.02, 0.02, "float"),
    "hold_sessions": (1, 2, "int"),
}


def _session_date(df):
    # Clave de sesión (día de calendario) a partir del propio índice,
    # sin depender de ninguna barra futura.
    return df.index.normalize()


def indicators(df, dia_entrada, umbral_debilidad, hold_sessions):
    # La hora de cierre de sesión es un rasgo FIJO del calendario de
    # cotización (la hora en la que siempre llega la última barra del día
    # en este feed), no un estadístico de precios ni un valor que dependa
    # de barras futuras: se deriva únicamente de las marcas de tiempo del
    # índice, que están disponibles desde el primer momento.
    close_hour = int(df.index.hour.max())

    session_date = _session_date(df)

    # Open de la sesión en curso: para cualquier barra, es el open de la
    # PRIMERA barra de su mismo día, que siempre ocurrió en el pasado (o es
    # la propia barra). Nunca se usa una barra posterior.
    session_open = df.groupby(session_date)["open"].transform("first")

    # Retorno acumulado de la sesión hasta la barra actual (continuo).
    session_return = df["close"] / session_open - 1.0

    is_session_close = (df.index.hour == close_hour).astype(int)
    weekday = pd.Series(df.index.weekday, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["is_session_close"] = is_session_close
    out["weekday"] = weekday
    out["close_hour"] = float(close_hour)
    out["dia_entrada_param"] = float(dia_entrada)
    out["umbral_debilidad_param"] = float(umbral_debilidad)
    out["hold_sessions_param"] = float(hold_sessions)
    return out


def generate_signals(df, dia_entrada, umbral_debilidad, hold_sessions):
    ind = indicators(df, dia_entrada, umbral_debilidad, hold_sessions)

    is_close = ind["is_session_close"].to_numpy().astype(bool)
    weekday = ind["weekday"].to_numpy()
    session_return = ind["session_return"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Posiciones (en orden temporal) de todas las barras de cierre de
    # sesión. Solo se decide y se actúa en estas barras.
    close_positions = np.flatnonzero(is_close)

    hold = int(round(hold_sessions))
    dia_objetivo = int(round(dia_entrada))

    for rank, pos in enumerate(close_positions):
        if weekday[pos] == dia_objetivo and session_return[pos] < umbral_debilidad:
            entries[pos] = True
            exit_rank = rank + hold
            if exit_rank < len(close_positions):
                exits[close_positions[exit_rank]] = True
            # Si no hay suficientes sesiones futuras en los datos, no se
            # fuerza una salida artificial: simplemente no se genera esa
            # señal (no se inventa información que no existe todavía).

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)