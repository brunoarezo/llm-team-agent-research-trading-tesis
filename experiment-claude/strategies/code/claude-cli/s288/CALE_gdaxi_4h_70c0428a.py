import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_a": (0, 4, "int"),           # día de la semana objetivo 1 (0=lunes ... 4=viernes)
    "dia_b": (0, 4, "int"),           # día de la semana objetivo 2 (0=lunes ... 4=viernes)
    "umbral_cesion": (-1.5, 1.5, "float"),  # umbral de retorno normalizado (en unidades de ATR) del día previo
    "n_atr": (5, 30, "int"),          # ventana (en días) para el ATR diario
    "max_barras": (1, 6, "int"),      # nº máximo de barras de 4h que se mantiene la posición
}


def _daily_ohlc(df):
    """Agrega el marco intradía a barras diarias usando solo información
    que ya está cerrada dentro de cada día (sin mirar hacia adelante)."""
    day_key = df.index.normalize()
    daily = pd.DataFrame({
        "open": df["open"].groupby(day_key).transform("first"),
        "close": df["close"],
    })
    # Agregación real a nivel diario (una fila por día)
    agg = pd.DataFrame({
        "high": df["high"].groupby(day_key).max(),
        "low": df["low"].groupby(day_key).min(),
        "close": df["close"].groupby(day_key).last(),
    })
    return day_key, agg


def indicators(df, dia_a, dia_b, umbral_cesion, n_atr, max_barras):
    day_key = df.index.normalize()
    day_key_series = pd.Series(day_key, index=df.index)

    _, daily = _daily_ohlc(df)

    # True range diario usando el cierre del día ANTERIOR (dato ya conocido)
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado EXCLUYENDO el propio día X: usa solo los n_atr días
    # previos a X (tr.shift(1) antes del rolling).
    atr_excl = tr.shift(1).rolling(n_atr, min_periods=n_atr).mean()

    # Retorno (en precio) del propio día X, conocido recién al cierre de X.
    daily_ret = daily["close"].diff()

    # Retorno del día X normalizado por el ATR de los días previos a X.
    # Esto queda "fijado" al cierre de X, es decir, disponible ANTES de
    # que empiece el día X+1.
    norm_dia_x = daily_ret / atr_excl

    # Para usarlo como "día hábil anterior ya cerrado" en el día D,
    # desplazamos una posición hacia adelante en el calendario diario:
    # norm_prev[D] = norm_dia_x[D-1]  (información ya cerrada antes de D).
    norm_prev = norm_dia_x.shift(1)

    # Mapear el valor diario (conocido antes de que empiece cada día) a
    # todas las barras intradía de ese día.
    retorno_dia_prev_normalizado = day_key_series.map(norm_prev)

    # Primera barra del día: comparación solo con la barra ANTERIOR
    # (shift positivo, no mira al futuro).
    es_primera_barra = (day_key_series != day_key_series.shift(1)).astype(int)

    weekday = pd.Series(df.index.weekday, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "retorno_dia_prev_normalizado": retorno_dia_prev_normalizado,
            "es_primera_barra": es_primera_barra,
            "weekday": weekday,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_a, dia_b, umbral_cesion, n_atr, max_barras):
    ind = indicators(df, dia_a, dia_b, umbral_cesion, n_atr, max_barras)

    dia_valido = ind["weekday"].isin([float(dia_a), float(dia_b)])
    primera_barra = ind["es_primera_barra"].fillna(0).astype(bool)
    condicion_cesion = ind["retorno_dia_prev_normalizado"] <= umbral_cesion
    condicion_cesion = condicion_cesion.fillna(False)

    entries = (primera_barra & dia_valido & condicion_cesion).fillna(False)
    entries = entries.astype(bool)

    # Salida tras max_barras barras de 4h desde la entrada (desplazamiento
    # hacia adelante en el tiempo: usa solo entradas YA ocurridas, no futuras).
    exits = entries.shift(max_barras).fillna(False).astype(bool)

    return entries, exits