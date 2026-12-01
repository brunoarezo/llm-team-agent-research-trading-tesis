import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "atr_period": (7, 28, "int"),
    "atr_mult": (0.5, 2.5, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, lookback, atr_period, atr_mult, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    # Mínimo de las 'lookback' barras previas a la actual (excluye la barra actual)
    prior_low_min = low.shift(1).rolling(window=lookback, min_periods=lookback).min()

    # ATR(atr_period) clásico, usando solo información hasta la barra actual
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    bar_range = high - low
    midpoint = (high + low) / 2.0

    # Máximo de las 'hold_bars' barras previas a la actual (para la condición de salida)
    prior_high_max = high.shift(1).rolling(window=hold_bars, min_periods=hold_bars).max()

    out = pd.DataFrame(
        {
            "prior_low_min": prior_low_min,
            "atr": atr,
            "atr_threshold": atr * atr_mult,
            "bar_range": bar_range,
            "midpoint": midpoint,
            "prior_high_max": prior_high_max,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, atr_period, atr_mult, hold_bars):
    ind = indicators(df, lookback, atr_period, atr_mult, hold_bars)

    low = df["low"]
    close = df["close"]

    valid = ind["prior_low_min"].notna() & ind["atr"].notna()

    swept_and_closed_above = (
        (low < ind["prior_low_min"]) & (close > ind["prior_low_min"])
    )
    closed_strong = close > ind["midpoint"]
    range_expansion = ind["bar_range"] > ind["atr_threshold"]

    entries = (swept_and_closed_above & closed_strong & range_expansion & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    for i in entry_idx:
        entry_close_level = close_arr[i]  # nivel de referencia no usado directamente
        entry_low = low_arr[i]  # stop lógico: cierre por debajo del low de la barra de entrada
        target_end = min(i + hold_bars, n - 1)

        exit_pos = None
        # Buscar hacia adelante desde la barra siguiente a la entrada
        for j in range(i + 1, target_end + 1):
            # Condición de recuperación: cierre supera el máximo de las hold_bars barras
            # previas a la ENTRADA (nivel fijo calculado antes de entrar, sin mirar el futuro)
            recovery_level = ind["prior_high_max"].iat[i] if not math.isnan(ind["prior_high_max"].iat[i]) else None
            stop_hit = close_arr[j] < entry_low

            hit_target = False
            if recovery_level is not None and close_arr[j] > recovery_level:
                hit_target = True

            if hit_target or stop_hit:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = target_end

        if exit_pos < n:
            exits.iat[exit_pos] = True

    return entries, exits