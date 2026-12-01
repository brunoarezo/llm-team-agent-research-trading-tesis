import pandas as pd
import numpy as np

PARAM_SPACE = {
    "wday_in": (0, 4, "int"),
    "hora_in": (0, 23, "int"),
    "ret_n": (2, 12, "int"),
    "trend_n": (10, 100, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, wday_in, hora_in, ret_n, trend_n, hold_bars):
    close = df["close"]

    # Día de la semana y hora de cada barra (0=lunes ... 4=viernes)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Retorno acumulado de las últimas ret_n barras (usa solo información pasada)
    cum_ret = close.pct_change(ret_n)

    # Media móvil de tendencia estructural (trend_n barras)
    trend_sma = close.rolling(trend_n).mean()

    # Distancia del cierre respecto a la media de tendencia
    dist_to_trend = (close - trend_sma) / trend_sma

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["cum_ret"] = cum_ret
    out["trend_sma"] = trend_sma
    out["dist_to_trend"] = dist_to_trend
    return out


def generate_signals(df, wday_in, hora_in, ret_n, trend_n, hold_bars):
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    cum_ret = close.pct_change(ret_n)
    trend_sma = close.rolling(trend_n).mean()

    is_target_day = dow == wday_in
    is_target_hour = hour == hora_in
    is_weak = cum_ret < 0
    is_uptrend = close > trend_sma

    entries = is_target_day & is_target_hour & is_weak & is_uptrend
    entries = entries.fillna(False).astype(bool)

    # Salida hold_bars barras después de cada entrada
    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    return entries, exits