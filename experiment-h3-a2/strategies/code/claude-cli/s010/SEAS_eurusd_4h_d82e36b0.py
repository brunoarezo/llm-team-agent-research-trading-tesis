import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),        # 0=lunes ... 4=viernes; centrado en 2=miércoles
    "hour_open": (0, 23, "int"),       # hora UTC objetivo; se mapea al bloque de 4h que la contiene
    "filter_len": (5, 30, "int"),      # longitud de la SMA de tendencia
    "hold_bars": (1, 10, "int"),       # barras de 4h que se mantiene la posición
    "stop_lookback": (3, 12, "int"),   # ventana del mínimo de cierre para el stop
}


def indicators(df, entry_dow, hour_open, filter_len, hold_bars, stop_lookback):
    close = df["close"]

    # SMA de tendencia calculada con datos hasta la barra previa (sin lookahead)
    sma = close.rolling(window=filter_len, min_periods=filter_len).mean()
    prev_close = close.shift(1)
    prev_sma = sma.shift(1)

    # Nivel de stop: mínimo de cierre de las 'stop_lookback' barras ya cerradas
    stop_level = close.shift(1).rolling(window=stop_lookback, min_periods=stop_lookback).min()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    # bucket de 4h dentro del día (0..5), robusto a la convención horaria de la fuente de datos
    hour_bucket = (hour // 4).astype(int)
    target_bucket = int(hour_open) // 4

    out = pd.DataFrame(
        {
            "sma_filter": sma,
            "prev_close": prev_close,
            "prev_sma": prev_sma,
            "stop_level": stop_level,
            "dow": dow,
            "hour": hour,
            "hour_bucket": hour_bucket,
            "target_bucket": target_bucket,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_dow, hour_open, filter_len, hold_bars, stop_lookback):
    close = df["close"]
    ind = indicators(df, entry_dow, hour_open, filter_len, hold_bars, stop_lookback)

    dow_match = ind["dow"] == entry_dow
    hour_match = ind["hour_bucket"] == ind["target_bucket"]

    # Filtro de tendencia grueso: la barra previa ya cerrada debe estar por encima de su SMA
    trend_ok = ind["prev_close"] > ind["prev_sma"]

    entries = (dow_match & hour_match & trend_ok).fillna(False).astype(bool)

    # Salida por tiempo fijo: 'hold_bars' barras después de cada entrada
    time_exit = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada: el cierre cae por debajo del mínimo de las últimas 'stop_lookback' barras cerradas
    stop_exit = (close < ind["stop_level"]).fillna(False)

    exits = (time_exit | stop_exit).fillna(False).astype(bool)

    return entries, exits