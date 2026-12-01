import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 60, "int"),          # ventana del canal de ruptura (barras de 4h)
    "atr_n": (5, 30, "int"),       # periodo del ATR
    "break_k": (0.0, 2.0, "float"),   # exceso mínimo de ruptura, en múltiplos de ATR
    "vol_mult": (0.8, 3.0, "float"),  # múltiplo sobre la mediana de volumen exigido en la ruptura
    "stop_atr": (0.5, 4.0, "float"),  # distancia del stop, en múltiplos de ATR, bajo el nivel de ruptura
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, n, atr_n, break_k, vol_mult, stop_atr):
    m = max(2, n // 2)

    # Máximo de las últimas n barras EXCLUYENDO la actual (breakout de largo plazo)
    rolling_high_prev = df["high"].rolling(n, min_periods=n).max().shift(1)

    # Mínimo de las últimas m barras EXCLUYENDO la actual (salida por reversión corta)
    rolling_low_prev = df["low"].rolling(m, min_periods=m).min().shift(1)

    # Mediana de volumen de las últimas n barras EXCLUYENDO la actual
    vol_median_prev = df["volume"].rolling(n, min_periods=n).median().shift(1)

    atr = _atr(df, atr_n)

    # Exceso de la ruptura medido en unidades de ATR
    breakout_excess_atr = (df["close"] - rolling_high_prev) / atr

    # Umbral de participación exigido
    vol_threshold = vol_median_prev * vol_mult

    # Nivel de stop: máximo de ruptura de referencia menos stop_atr * ATR
    stop_level = rolling_high_prev - stop_atr * atr

    out = pd.DataFrame(
        {
            "rolling_high_prev": rolling_high_prev,
            "rolling_low_prev": rolling_low_prev,
            "atr": atr,
            "vol_median_prev": vol_median_prev,
            "vol_threshold": vol_threshold,
            "breakout_excess_atr": breakout_excess_atr,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, atr_n, break_k, vol_mult, stop_atr):
    ind = indicators(df, n, atr_n, break_k, vol_mult, stop_atr)

    close = df["close"]
    volume = df["volume"]

    breakout_up = close > ind["rolling_high_prev"]
    excess_ok = ind["breakout_excess_atr"] > break_k
    participation_ok = volume > ind["vol_threshold"]

    entries = breakout_up & excess_ok & participation_ok
    entries = entries.fillna(False)

    exit_range = close < ind["rolling_low_prev"]
    exit_stop = close < ind["stop_level"]

    exits = exit_range | exit_stop
    exits = exits.fillna(False)

    return entries, exits