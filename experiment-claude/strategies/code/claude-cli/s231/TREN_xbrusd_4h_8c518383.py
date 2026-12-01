import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 30, "int"),
    "slow_ma": (20, 100, "int"),
    "min_bars_below": (1, 10, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, fast_ma, slow_ma, min_bars_below, hold_max):
    close = df["close"]

    fast = close.rolling(fast_ma).mean()
    slow = close.rolling(slow_ma).mean()
    ma_diff = fast - slow

    # Racha de barras consecutivas con close por debajo de la media rápida,
    # calculada solo con información pasada/actual (causal).
    below_fast = close < fast
    change_block = (below_fast != below_fast.shift(1)).cumsum()
    below_streak = below_fast.groupby(change_block).cumcount() + 1
    below_streak = below_streak.where(below_fast, 0).astype(float)
    below_streak[fast.isna()] = np.nan

    out = pd.DataFrame(
        {
            "fast_ma": fast,
            "slow_ma": slow,
            "ma_diff": ma_diff,
            "below_streak": below_streak,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_ma, slow_ma, min_bars_below, hold_max):
    close = df["close"]
    ind = indicators(df, fast_ma, slow_ma, min_bars_below, hold_max)
    fast = ind["fast_ma"]
    slow = ind["slow_ma"]
    below_streak = ind["below_streak"]

    # Cruce alcista del close sobre la media rápida (usa solo la barra
    # actual y la anterior, ambas cerradas).
    cross_up = (close > fast) & (close.shift(1) <= fast.shift(1))

    # Racha de barras por debajo de la media rápida, medida justo antes
    # del cruce (barra anterior), para no usar información de la barra
    # de entrada en la condición de racha previa.
    prior_streak = below_streak.shift(1)

    structure_ok = (fast > slow) & (close > slow)

    entries = (
        cross_up
        & (prior_streak >= min_bars_below)
        & structure_ok
    ).fillna(False)

    # Salida por ruptura de la media lenta.
    slow_break_exit = (close < slow).fillna(False)

    # Salida por tiempo máximo en la operación: se cuenta, de forma
    # causal, cuántas barras han pasado desde la última entrada.
    idx = np.arange(len(df))
    entry_idx = pd.Series(np.where(entries.values, idx, np.nan), index=df.index)
    last_entry_idx = entry_idx.ffill()
    bars_since_entry = idx - last_entry_idx
    hold_exit = (bars_since_entry >= hold_max) & last_entry_idx.notna()

    exits = (slow_break_exit | hold_exit).fillna(False)

    return entries.astype(bool), exits.astype(bool)