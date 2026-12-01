import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (60, 200, "int"),        # lookback en barras de 4h para momentum y SMA (~120 = 20 dias)
    "stop_lookback": (10, 40, "int"), # barras de 4h para el minimo de proteccion de reversion (~20)
}


def indicators(df, n_mom, stop_lookback):
    close = df["close"]
    low = df["low"]

    # Momentum de N barras: close[t]/close[t-n_mom] - 1 (solo pasado/presente)
    momentum = close / close.shift(n_mom) - 1.0

    # Filtro de tendencia: SMA de N barras (incluye la barra actual, nunca futura)
    sma = close.rolling(window=n_mom, min_periods=n_mom).mean()

    # Nivel de proteccion: minimo de las 'stop_lookback' barras PREVIAS (excluye la barra actual)
    stop_level = low.shift(1).rolling(window=stop_lookback, min_periods=stop_lookback).min()

    # Marca los puntos de muestreo: ultima barra de 4h cerrada del lunes (0) y del jueves (3),
    # asumiendo grid de 4h con horas 00/04/08/12/16/20 -> la ultima barra del dia es la de hora 20.
    weekday = df.index.weekday
    hour = df.index.hour
    sampling_flag = ((weekday == 0) | (weekday == 3)) & (hour == 20)

    out = pd.DataFrame(
        {
            "momentum": momentum,
            "sma": sma,
            "stop_level": stop_level,
            "sampling_flag": sampling_flag.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_mom, stop_lookback):
    ind = indicators(df, n_mom, stop_lookback)
    close = df["close"]

    trend_ok = (ind["momentum"] > 0) & (close > ind["sma"])
    sampling_mask = ind["sampling_flag"] > 0.5

    # Entrar/mantener largo solo evaluado en los puntos de muestreo (lunes/jueves)
    entries = sampling_mask & trend_ok

    # Salida en el siguiente punto de muestreo si se rompe momentum o SMA
    exit_sampling = sampling_mask & (~trend_ok)

    # Salida inmediata en cualquier barra por reversion brusca (close bajo el minimo previo)
    exit_stop = close < ind["stop_level"]

    exits = exit_sampling | exit_stop

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits