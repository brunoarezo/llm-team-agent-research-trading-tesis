import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "reclaim_window": (1, 5, "int"),
    "vol_mult": (0.8, 3.0, "float"),
    "stop_mult": (0.3, 2.5, "float"),
    "exit_lookback": (5, 30, "int"),
}


def indicators(df, lookback, reclaim_window, vol_mult, stop_mult, exit_lookback):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    volume = df["volume"]

    # Mínimo de las `lookback` barras previas (sin incluir la barra actual)
    prior_min = low.shift(1).rolling(window=lookback, min_periods=lookback).min()

    # ¿La barra actual perfora ese mínimo previo?
    sweep_now = low < prior_min

    # ¿Hubo un barrido en alguna de las últimas `reclaim_window` barras (incluyendo la actual)?
    swept_recently = sweep_now.rolling(window=reclaim_window, min_periods=1).max().astype(bool)

    # Nivel del mínimo previo al barrido más reciente dentro de la ventana:
    # usamos el prior_min vigente en la barra donde ocurrió el barrido más reciente.
    # Aproximación causal: tomamos el máximo de prior_min en las barras donde sweep_now fue True
    # dentro de la ventana de reclaim_window (sin mirar al futuro).
    sweep_level = prior_min.where(sweep_now)
    reclaim_level = sweep_level.rolling(window=reclaim_window, min_periods=1).max()

    # Mínimo absoluto alcanzado durante el barrido dentro de la ventana (para el stop)
    low_during_sweep = low.where(sweep_now)
    sweep_abs_low = low_during_sweep.rolling(window=reclaim_window, min_periods=1).min()

    # ATR(14) clásico, causal
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # Volumen: mediana de las `lookback` barras previas (sin incluir la actual)
    vol_median_prior = volume.shift(1).rolling(window=lookback, min_periods=lookback).median()
    vol_ratio = volume / vol_median_prior

    # Recuperación: cierre actual por encima del nivel barrido
    reclaim_close = close - reclaim_level

    # Máximo de cierres de las últimas `exit_lookback` barras (sin incluir actual, para no mirar futuro en la señal de salida)
    rolling_close_max = close.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).max()

    out = pd.DataFrame({
        "prior_min": prior_min,
        "swept_recently": swept_recently.astype(float),
        "reclaim_level": reclaim_level,
        "sweep_abs_low": sweep_abs_low,
        "atr14": atr14,
        "vol_ratio": vol_ratio,
        "reclaim_close": reclaim_close,
        "rolling_close_max": rolling_close_max,
    }, index=df.index)

    return out


def generate_signals(df, lookback, reclaim_window, vol_mult, stop_mult, exit_lookback):
    close = df["close"]
    ind = indicators(df, lookback, reclaim_window, vol_mult, stop_mult, exit_lookback)

    swept_recently = ind["swept_recently"] > 0
    reclaim_level = ind["reclaim_level"]
    sweep_abs_low = ind["sweep_abs_low"]
    atr14 = ind["atr14"]
    vol_ratio = ind["vol_ratio"]
    rolling_close_max = ind["rolling_close_max"]

    # Condición de entrada:
    # (1) hubo un barrido reciente, (2) el cierre actual recupera el nivel barrido,
    # (3) el volumen de la barra confirma participación
    reclaimed = close > reclaim_level
    volume_confirmed = vol_ratio > vol_mult

    entries = (
        swept_recently
        & reclaimed
        & volume_confirmed
        & reclaim_level.notna()
        & atr14.notna()
    ).fillna(False)

    # Condición de salida:
    # (a) el cierre cae por debajo del mínimo absoluto del barrido menos stop_mult*ATR -> stop
    # (b) el cierre supera el máximo de cierres de las últimas exit_lookback barras -> take profit
    stop_level = sweep_abs_low - stop_mult * atr14
    stop_hit = close < stop_level

    take_profit = close > rolling_close_max

    exits = (stop_hit | take_profit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits