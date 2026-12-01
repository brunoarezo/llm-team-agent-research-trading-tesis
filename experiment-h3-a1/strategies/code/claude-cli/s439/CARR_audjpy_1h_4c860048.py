import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 4, "int"),
    "hora_salida": (5, 11, "int"),
    "ret_prev_max": (-0.006, 0.001, "float"),
    "tendencia_lookback": (60, 500, "int"),
}


def indicators(df, hora_entrada, hora_salida, ret_prev_max, tendencia_lookback):
    close = df["close"]

    # Retorno del día natural anterior completo: tomamos el close diario
    # (último valor conocido de cada día calendario) y calculamos su
    # variación porcentual respecto al día previo, sin usar información
    # futura: para cada barra, el valor representa el retorno del último
    # día natural ya cerrado antes de esa barra.
    day = df.index.normalize()
    daily_close = close.groupby(day).last()
    daily_ret = daily_close.pct_change()

    # Mapeamos, para cada barra, el retorno del día natural anterior
    # (shift(1) sobre la serie diaria asegura que es un día ya cerrado).
    prev_day_ret_by_day = daily_ret.shift(1)
    ret_prev_day = day.map(prev_day_ret_by_day)
    ret_prev_day = pd.Series(ret_prev_day, index=df.index)

    # Media de tendencia (solo datos pasados, rolling estándar).
    trend_ma = close.rolling(window=tendencia_lookback, min_periods=tendencia_lookback).mean()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_prev_day"] = ret_prev_day
    out["trend_ma"] = trend_ma
    out["close_above_trend"] = close - trend_ma
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, hora_salida, ret_prev_max, tendencia_lookback):
    ind = indicators(df, hora_entrada, hora_salida, ret_prev_max, tendencia_lookback)

    hour = ind["hour"]
    ret_prev_day = ind["ret_prev_day"]
    trend_ok = ind["close_above_trend"] > 0

    pullback_ok = ret_prev_day <= ret_prev_max

    entries = (
        (hour == hora_entrada)
        & pullback_ok
        & trend_ok
        & ret_prev_day.notna()
        & ind["trend_ma"].notna()
    )

    exits = (hour == hora_salida)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits