import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 40, "int"),
    "range_period": (10, 40, "int"),
    "percentile_lookback": (100, 900, "int"),
    "percentile_threshold": (10.0, 60.0, "float"),
    "exit_channel_period": (3, 20, "int"),
}

MAX_BARS_HELD = 80  # tiempo máximo en posición, fijado por la idea original


def indicators(df, atr_period, range_period, percentile_lookback,
                percentile_threshold, exit_channel_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period).mean()

    # Percentil (0-100) del ATR actual dentro de su propia ventana histórica
    # de percentile_lookback barras. Ventana estrictamente hacia atrás:
    # en la fila t solo entran valores de ATR hasta t inclusive, nunca futuros.
    def _pct_rank(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return (valid <= last).mean() * 100.0

    atr_percentile = atr.rolling(percentile_lookback, min_periods=percentile_lookback).apply(
        _pct_rank, raw=True
    )

    # Canal de entrada: máximo de las range_period barras ANTERIORES (excluida la actual)
    entry_channel_high = high.shift(1).rolling(range_period).max()

    # Canal de salida: mínimo de las exit_channel_period barras ANTERIORES (excluida la actual)
    exit_channel_low = low.shift(1).rolling(exit_channel_period).min()

    return pd.DataFrame(
        {
            "atr": atr,
            "atr_percentile": atr_percentile,
            "entry_channel_high": entry_channel_high,
            "exit_channel_low": exit_channel_low,
        },
        index=df.index,
    )


def generate_signals(df, atr_period, range_period, percentile_lookback,
                      percentile_threshold, exit_channel_period):
    ind = indicators(
        df, atr_period, range_period, percentile_lookback,
        percentile_threshold, exit_channel_period,
    )

    close = df["close"]

    # Filtro de compresión: el ATR de la barra PREVIA a la ruptura (por eso
    # se usa .shift(1) sobre el percentil, que ya en sí es puramente pasado)
    # debe estar por debajo del percentil elegido de su distribución histórica.
    compression = ind["atr_percentile"].shift(1) < percentile_threshold

    # Ruptura del canal de range_period barras
    breakout = close > ind["entry_channel_high"]

    entries_raw = (breakout & compression).fillna(False).to_numpy()
    exit_low = ind["exit_channel_low"].to_numpy()
    close_vals = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            channel_exit = (not np.isnan(exit_low[i])) and (close_vals[i] < exit_low[i])
            time_exit = bars_held >= MAX_BARS_HELD
            if channel_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_raw[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits