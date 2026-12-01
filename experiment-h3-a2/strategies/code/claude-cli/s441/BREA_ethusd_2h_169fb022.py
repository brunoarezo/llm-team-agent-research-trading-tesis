import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (15, 100, "int"),
    "compression_q": (0.1, 0.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_lookback": (5, 30, "int"),
    "atr_stop_mult": (1.0, 4.0, "float"),
}


def indicators(df, lookback, compression_q, vol_mult, exit_lookback, atr_stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    roll_high = high.rolling(lookback).max()
    roll_low = low.rolling(lookback).min()
    channel_width = roll_high - roll_low
    rel_width = channel_width / close

    # Cuantil de compresión calculado solo con información pasada (rolling,
    # sin mirar al futuro): umbral móvil de los últimos 500 valores de rel_width.
    compression_threshold = rel_width.rolling(500, min_periods=lookback).quantile(
        compression_q
    )
    is_compressed = rel_width <= compression_threshold

    # Ruptura: cierre actual supera el máximo de los cierres de las
    # `lookback` barras PREVIAS (excluye la barra actual con shift(1)).
    prior_close_max = close.shift(1).rolling(lookback).max()
    breakout = close > prior_close_max

    # Participación: volumen de la barra actual vs mediana de volumen de
    # las `lookback` barras previas (también excluyendo la actual).
    prior_vol_median = volume.shift(1).rolling(lookback).median()
    vol_participation = volume / prior_vol_median

    # Canal de salida: mínimo de los cierres de las últimas `exit_lookback`
    # barras PREVIAS.
    exit_channel_low = close.shift(1).rolling(exit_lookback).min()

    # ATR(14) clásico, usando solo datos hasta la barra actual.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["rel_width"] = rel_width
    out["compression_threshold"] = compression_threshold
    out["is_compressed"] = is_compressed.astype(float)
    out["prior_close_max"] = prior_close_max
    out["breakout"] = breakout.astype(float)
    out["vol_participation"] = vol_participation
    out["exit_channel_low"] = exit_channel_low
    out["atr14"] = atr14
    return out


def generate_signals(df, lookback, compression_q, vol_mult, exit_lookback, atr_stop_mult):
    ind = indicators(
        df,
        lookback=lookback,
        compression_q=compression_q,
        vol_mult=vol_mult,
        exit_lookback=exit_lookback,
        atr_stop_mult=atr_stop_mult,
    )

    close = df["close"]

    long_signal = (
        (ind["is_compressed"] > 0)
        & (ind["breakout"] > 0)
        & (ind["vol_participation"] > vol_mult)
    ).fillna(False)

    # La entrada se evalúa al cierre de la barra actual y se ejecuta en la
    # apertura de la siguiente: se desplaza la señal una barra hacia
    # adelante (shift(1), no shift negativo) para no operar en el mismo
    # cierre que la genera.
    entries = long_signal.shift(1).fillna(False).astype(bool)

    # Nivel de stop estructural fijado en la barra de entrada (= barra de la
    # señal, una antes de la ejecución), usando ATR disponible en ese
    # momento. Se propaga hacia adelante solo mientras no haya una nueva
    # entrada, y se recalcula en cada nueva entrada.
    entry_price = close.shift(1).where(entries)
    entry_atr = ind["atr14"].shift(1).where(entries)
    entry_price = entry_price.ffill()
    entry_atr = entry_atr.ffill()
    stop_level = entry_price - atr_stop_mult * entry_atr

    exit_channel_break = (close < ind["exit_channel_low"]).fillna(False)
    stop_break = (close < stop_level).fillna(False)

    exits = (exit_channel_break | stop_break).astype(bool)

    return entries, exits