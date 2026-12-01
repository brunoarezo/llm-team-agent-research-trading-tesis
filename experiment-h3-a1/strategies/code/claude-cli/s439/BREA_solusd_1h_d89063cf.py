import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_bars": (8, 60, "int"),
    "comp_pct": (0.1, 0.5, "float"),
    "lookback": (50, 400, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "exit_bars": (4, 30, "int"),
}


def indicators(df, range_bars, comp_pct, lookback, vol_mult, exit_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango normalizado del canal (compresión), usando solo barras previas
    # cerradas (shift(1) para excluir la barra actual del propio canal).
    rolling_high = high.shift(1).rolling(range_bars).max()
    rolling_low = low.shift(1).rolling(range_bars).min()
    width = (rolling_high - rolling_low) / close.shift(1)

    # Percentil de compresión calculado sobre una ventana móvil de 'lookback'
    # observaciones pasadas (sin incluir la actual), por lo tanto no usa
    # información futura.
    width_threshold = width.shift(1).rolling(lookback).quantile(comp_pct)
    is_compressed = width <= width_threshold

    # Volumen respecto a su mediana móvil pasada
    vol_median = volume.shift(1).rolling(lookback).median()
    vol_ratio = volume / vol_median

    # Nivel de ruptura: máximo de las range_bars barras previas (igual que
    # rolling_high, reutilizado para claridad semántica)
    breakout_level = rolling_high

    out = pd.DataFrame(index=df.index)
    out["width"] = width
    out["width_threshold"] = width_threshold
    out["is_compressed"] = is_compressed.astype(float)
    out["vol_ratio"] = vol_ratio
    out["breakout_level"] = breakout_level
    out["exit_low"] = low.shift(1).rolling(exit_bars).min()
    return out


def generate_signals(df, range_bars, comp_pct, lookback, vol_mult, exit_bars):
    ind = indicators(df, range_bars, comp_pct, lookback, vol_mult, exit_bars)
    close = df["close"]

    was_compressed = ind["is_compressed"].shift(1).fillna(False).astype(bool)
    breakout = close > ind["breakout_level"]
    vol_confirm = ind["vol_ratio"] > vol_mult

    entries = (was_compressed & breakout & vol_confirm).fillna(False)

    # Nivel de referencia del canal roto en el momento de la entrada: se
    # mantiene fijo (forward-fill) mientras dura la posición para poder
    # comparar el close actual contra el "techo" que disparó la entrada,
    # sin mirar al futuro.
    trigger_level = ind["breakout_level"].where(entries).ffill()

    exit_trailing = close < ind["exit_low"]
    exit_reentry = close < trigger_level

    exits = (exit_trailing | exit_reentry).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits