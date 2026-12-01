import pandas as pd
import numpy as np

# Horas (formato 24h, asumiendo timestamps de apertura de barra en CET) que
# delimitan la sesión de Nueva York dentro del ciclo de 23h del CFD del S&P.
# Son parámetros estructurales del patrón de calendario, no de optimización:
# no cambian con el activo ni con el régimen, así que se dejan fijos.
NY_OPEN_HOUR = 15
NY_CLOSE_HOUR = 21

PARAM_SPACE = {
    "umbral_caida": (0.5, 3.0, "float"),
    "n_tendencia": (200, 600, "int"),
    "n_vol": (10, 40, "int"),
}


def indicators(df, umbral_caida, n_tendencia, n_vol):
    close = df["close"]
    low = df["low"]

    # Series de horas alineada como pandas.Series (nunca ndarray suelto) para
    # poder encadenar .where()/.shift()/.groupby() sin errores de tipo.
    hour = pd.Series(df.index.hour, index=df.index)

    is_ny_open = hour == NY_OPEN_HOUR
    is_ny_close = hour == NY_CLOSE_HOUR
    is_ny_session = (hour >= NY_OPEN_HOUR) & (hour <= NY_CLOSE_HOUR)

    # Precio de referencia: último cierre conocido de la sesión de NY, propagado
    # solo hacia adelante (ffill es causal: usa exclusivamente valores pasados).
    ny_close_price = close.where(is_ny_close)
    last_ny_close = ny_close_price.ffill()

    # Retorno del tramo nocturno, evaluado en la barra de apertura de NY (t):
    # close.shift(1) = cierre de la última barra nocturna cerrada (t-1).
    # last_ny_close.shift(1) = cierre de NY del día anterior, visto desde t-1.
    raw_overnight_return = close.shift(1) / last_ny_close.shift(1) - 1.0
    night_return = raw_overnight_return.where(is_ny_open)

    # Desviación típica de los retornos nocturnos de las n_vol sesiones previas
    # (se excluye la sesión actual con shift(1) sobre la serie ya reducida a
    # una observación por día, no sobre el índice horario completo).
    night_only = night_return.dropna()
    vol_only = night_only.rolling(n_vol, min_periods=n_vol).std().shift(1)
    night_vol = vol_only.reindex(df.index)

    # Media móvil de tendencia sobre cierres horarios, evaluada con datos
    # estrictamente anteriores a la barra de entrada (shift(1) más abajo).
    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    # Mínimo del tramo nocturno: cummin causal de los "low" en las barras
    # fuera de la sesión de NY, agrupado por bloque (tramo nocturno + sesión
    # de NY siguiente) y propagado (ffill) durante la sesión para el stop.
    session_id = is_ny_close.shift(1, fill_value=False).cumsum()
    low_night_only = low.where(~is_ny_session)
    night_low = low_night_only.groupby(session_id).transform(
        lambda s: s.cummin().ffill()
    )

    out = pd.DataFrame(index=df.index)
    out["night_return"] = night_return
    out["night_vol"] = night_vol
    out["sma_tendencia"] = sma_tendencia
    out["night_low"] = night_low
    out["umbral_dinamico"] = -umbral_caida * night_vol
    return out


def generate_signals(df, umbral_caida, n_tendencia, n_vol):
    close = df["close"]
    low = df["low"]

    hour = pd.Series(df.index.hour, index=df.index)
    is_ny_open = hour == NY_OPEN_HOUR
    is_ny_close = hour == NY_CLOSE_HOUR
    is_ny_session = (hour >= NY_OPEN_HOUR) & (hour <= NY_CLOSE_HOUR)

    ind = indicators(df, umbral_caida, n_tendencia, n_vol)
    night_return = ind["night_return"]
    night_vol = ind["night_vol"]
    sma_tendencia = ind["sma_tendencia"]
    night_low = ind["night_low"]

    umbral_dinamico = -umbral_caida * night_vol

    cond_caida = night_return < umbral_dinamico
    cond_tendencia = close.shift(1) > sma_tendencia.shift(1)

    entries = (is_ny_open & cond_caida & cond_tendencia).fillna(False)

    stop_hit = is_ny_session & (low < night_low)
    exits = (is_ny_close | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits