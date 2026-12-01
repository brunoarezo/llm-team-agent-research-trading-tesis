import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_min": (0.5, 2.5, "float"),
    "atr_len": (10, 150, "int"),
    "pos_max": (0.15, 0.6, "float"),
    "salida_barra": (1, 5, "int"),
}

# Hora fija (no parametro libre) de la ultima barra de 1h de la sesion regular
# americana (barra 15:00-16:00 ET). Es un hecho de calendario conocido de
# antemano, no se deriva del precio ni de barras futuras del dia.
SESSION_CLOSE_HOUR = 15


def indicators(df, rango_min, atr_len, pos_max, salida_barra):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # ATR clasico con solo datos pasados (rolling, sin centrar)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Identificador de sesion (dia calendario) usando solo la fecha de cada
    # barra, conocida en el momento en que la barra se forma.
    session_date = df.index.normalize()

    # Rango acumulado de la sesion EN CURSO, usando solo barras ya cerradas
    # hasta el momento actual (cummax/cummin): nunca mira barras futuras.
    session_high = high.groupby(session_date).cummax()
    session_low = low.groupby(session_date).cummin()
    session_range = session_high - session_low

    range_ratio = session_range / atr.replace(0.0, np.nan)

    rng_safe = session_range.replace(0.0, np.nan)
    close_pos = (close - session_low) / rng_safe

    # Numero de barra dentro de la sesion (1 = primera barra del dia), se
    # conoce en tiempo real a medida que llegan las barras, sin mirar el
    # futuro.
    day_bar_num = df.groupby(session_date).cumcount() + 1

    # La barra de cierre de la sesion regular se identifica por la HORA fija
    # de la propia marca temporal de la barra (dato de calendario disponible
    # en el instante en que la barra se forma), no por agrupar y mirar cual
    # es la ultima barra del dia completo (eso si requeriria datos futuros).
    is_session_close = (df.index.hour == SESSION_CLOSE_HOUR).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "session_range": session_range,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "day_bar_num": day_bar_num.astype(float),
            "is_session_close": is_session_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rango_min, atr_len, pos_max, salida_barra):
    ind = indicators(df, rango_min, atr_len, pos_max, salida_barra)

    is_close_bar = ind["is_session_close"] > 0.5
    wide_range = ind["range_ratio"] >= rango_min
    weak_close = ind["close_pos"] < pos_max

    entries = is_close_bar & wide_range & weak_close
    entries = entries.fillna(False)

    exits = ind["day_bar_num"] == salida_barra
    exits = exits.fillna(False)

    return entries, exits