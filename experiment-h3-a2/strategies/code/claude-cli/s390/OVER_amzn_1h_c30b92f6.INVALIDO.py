import numpy as np
import pandas as pd

PARAM_SPACE = {
    "close_pct": (0.1, 0.9, "float"),   # percentil máximo del rango intradía ya materializado para considerar el cierre "no eufórico"
    "ret_floor": (0.0, 0.05, "float"),  # mínimo retorno (negativo permitido) exigido a la sesión previa cerrada
    "close_hour": (13, 17, "int"),      # hora de la barra que representa el cierre de la sesión regular
    "open_hour": (8, 11, "int"),        # hora de la barra que representa la apertura de la sesión siguiente
}


def indicators(df, close_pct, ret_floor, close_hour, open_hour):
    day = df.index.normalize()

    # Retorno de la sesión previa YA CERRADA (solo usa información de días anteriores al actual).
    daily_close = df.groupby(day)["close"].last()
    daily_ret = daily_close.pct_change()
    # shift(1) es un LAG: en el día d devuelve el retorno del día d-1 (información ya conocida
    # al llegar el día d), nunca información del futuro.
    prev_session_ret = daily_ret.shift(1)
    prev_ret = day.map(prev_session_ret)
    prev_ret = pd.Series(prev_ret, index=df.index)

    # Rango intradía materializado HASTA LA BARRA ANTERIOR (lag de 1 barra dentro de cada día).
    day_series = pd.Series(day, index=df.index)
    cum_high = df.groupby(day_series)["high"].cummax()
    cum_low = df.groupby(day_series)["low"].cummin()
    cum_high_prev = cum_high.groupby(day_series).shift(1)
    cum_low_prev = cum_low.groupby(day_series).shift(1)

    rng_prev = cum_high_prev - cum_low_prev
    close_pos = (df["close"] - cum_low_prev) / rng_prev.replace(0.0, np.nan)

    hour = df.index.hour
    is_session_close_bar = pd.Series(hour == close_hour, index=df.index)
    is_session_open_bar = pd.Series(hour == open_hour, index=df.index)

    out = pd.DataFrame(
        {
            "prev_session_ret": prev_ret,
            "cum_high_prev": cum_high_prev,
            "cum_low_prev": cum_low_prev,
            "close_pos": close_pos,
            "is_session_close_bar": is_session_close_bar.astype(float),
            "is_session_open_bar": is_session_open_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_pct, ret_floor, close_hour, open_hour):
    ind = indicators(df, close_pct, ret_floor, close_hour, open_hour)

    close_pos = ind["close_pos"]
    prev_ret = ind["prev_session_ret"]
    is_close_bar = ind["is_session_close_bar"] > 0.5
    is_open_bar = ind["is_session_open_bar"] > 0.5

    not_euphoric = close_pos <= close_pct
    prev_ret_ok = prev_ret > -ret_floor

    entries = is_close_bar & not_euphoric & prev_ret_ok
    entries = entries.fillna(False)

    exits = is_open_bar.fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits