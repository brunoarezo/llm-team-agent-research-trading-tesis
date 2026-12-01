import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (14, 17, "int"),
    "n_trend": (10, 80, "int"),
}


def indicators(df, close_hour, n_trend):
    ma_trend = df["close"].rolling(window=n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_trend"] = ma_trend
    out["hour"] = df.index.hour
    out["is_close_bar"] = (out["hour"] == close_hour).astype(int)
    out["above_trend"] = (df["close"] > ma_trend).astype(int)
    return out


def generate_signals(df, close_hour, n_trend):
    close = df["close"]
    hour = df.index.to_series().dt.hour

    ma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    is_close_bar = (hour == close_hour)
    # primera barra de la sesion siguiente: primera barra cuyo hour ya no es
    # el de la sesion de contado, detectada como cambio de dia respecto a la
    # ultima barra de cierre marcada
    day = df.index.to_series().dt.normalize()

    above_trend = close > ma_trend

    entries = is_close_bar & above_trend
    entries = entries.fillna(False)

    # salida: primera barra cuyo dia calendario es distinto del dia de la
    # ultima entrada pendiente (equivalente a "primera barra de la sesion
    # siguiente"), implementado sin mirar al futuro: se marca salida en toda
    # barra cuyo dia es distinto del dia de la barra anterior y que sigue a
    # una entrada abierta el dia previo.
    day_change = day.ne(day.shift(1))
    day_change.iloc[0] = False

    exits = day_change & entries.shift(1, fill_value=False)
    # si hay dias sin cambio detectado (huecos de datos), forzar salida al
    # menos una barra despues de la entrada como red de seguridad
    forced_exit = entries.shift(1, fill_value=False) & (~day_change) & (~exits)
    exits = exits | forced_exit

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits