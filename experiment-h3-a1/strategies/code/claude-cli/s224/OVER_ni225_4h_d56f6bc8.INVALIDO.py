import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (0, 23, "int"),
    "ret_max": (0.3, 3.0, "float"),
    "hold_bars": (2, 8, "int"),
    "session_bars": (1, 6, "int"),
    "low_close_frac": (0.05, 0.5, "float"),
}


def indicators(df, hora_cierre, ret_max, hold_bars, session_bars, low_close_frac):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    # Barra de cierre de la sesión de Tokio: la última 4h del día japonés.
    is_close_bar = (df.index.hour == hora_cierre).astype(float)

    # Retorno de la sesión ya cerrada, desde la apertura de su primera barra
    # (session_bars barras atrás) hasta el cierre de la barra actual.
    session_open = open_.shift(session_bars - 1)
    session_return = close / session_open - 1.0

    # Volatilidad de referencia: desviación típica de los retornos barra a
    # barra sobre las últimas 50 barras cerradas.
    bar_return = close.pct_change()
    ret_std50 = bar_return.rolling(50, min_periods=50).std()

    # Umbral de capitulación: por debajo de esto la sesión se considera
    # pánico y se descarta la entrada.
    capitulation_threshold = -ret_max * ret_std50

    # Posición del cierre dentro del rango de su propia barra (0 = mínimo,
    # 1 = máximo).
    rng = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / rng

    out = pd.DataFrame(
        {
            "is_close_bar": is_close_bar,
            "session_return": session_return,
            "ret_std50": ret_std50,
            "capitulation_threshold": capitulation_threshold,
            "close_position": close_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, ret_max, hold_bars, session_bars, low_close_frac):
    ind = indicators(df, hora_cierre, ret_max, hold_bars, session_bars, low_close_frac)

    is_close_bar = ind["is_close_bar"] > 0.5
    # No es una jornada de capitulación: el retorno de la sesión no cayó
    # más allá de -ret_max desviaciones típicas.
    not_capitulation = ind["session_return"] > ind["capitulation_threshold"]
    # El cierre de la barra de entrada no es un cierre extremo hacia abajo.
    not_extreme_low_close = ind["close_position"] > low_close_frac

    entries = is_close_bar & not_capitulation & not_extreme_low_close
    entries = entries.fillna(False).astype(bool)

    # Salida hold_bars barras después de la entrada (cierre de la primera
    # barra de la siguiente sesión de Tokio). Shift positivo: usa
    # únicamente información pasada respecto de la barra de salida.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits