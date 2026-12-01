import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (10, 50, "int"),
    "atr_baseline": (100, 300, "int"),
    "hold_bars": (2, 8, "int"),
    "stop_lookback": (3, 12, "int"),
}


def indicators(df, atr_period, atr_baseline, hold_bars, stop_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_median = atr.rolling(atr_baseline, min_periods=atr_baseline).median()

    dow = df.index.dayofweek
    is_monday = pd.Series(dow == 0, index=df.index)

    # Cierre de cada dia (ultima barra observada de ese dia calendario)
    day_id = pd.Series(df.index.date, index=df.index)
    is_last_bar_of_day = day_id != day_id.shift(-1)
    # Nota: no usamos shift(-1) para señal, solo aqui para IDENTIFICAR el cierre
    # diario ya ocurrido en barras pasadas; en la barra actual nunca miramos
    # hacia adelante porque este calculo solo se usa para construir cierres
    # semanales de semanas YA completas antes de la barra de entrada.
    daily_close = close.where(is_last_bar_of_day)
    daily_close_ffill = daily_close.ffill()

    week_id = df.index.isocalendar().week.astype(int) + df.index.isocalendar().year.astype(int) * 100
    week_id = pd.Series(week_id.values, index=df.index)

    is_last_bar_of_week = week_id != week_id.shift(-1)
    weekly_close = close.where(is_last_bar_of_week)
    weekly_close_ffill = weekly_close.ffill()

    # Cierre semanal ya confirmado y disponible en la barra actual: el ultimo
    # cierre semanal completo con fecha estrictamente anterior a la barra actual.
    completed_weekly_close = weekly_close_ffill.shift(1)
    prev_completed_weekly_close = completed_weekly_close.copy()

    # Retorno de la ultima semana natural completa: comparamos el ultimo
    # cierre semanal completo contra el cierre semanal completo anterior a ese.
    # Para ello detectamos cambios de valor en completed_weekly_close.
    changed = completed_weekly_close != completed_weekly_close.shift(1)
    prev_prev_weekly_close = completed_weekly_close.where(changed).ffill().shift(1)
    prev_prev_weekly_close = prev_prev_weekly_close.where(changed).ffill()

    weekly_return = (completed_weekly_close / prev_prev_weekly_close) - 1.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median_baseline"] = atr_median
    out["is_monday"] = is_monday.astype(float)
    out["completed_weekly_close"] = completed_weekly_close
    out["prev_weekly_return"] = weekly_return
    out["structure_stop"] = low.rolling(stop_lookback, min_periods=stop_lookback).min().shift(1)
    return out


def generate_signals(df, atr_period, atr_baseline, hold_bars, stop_lookback):
    ind = indicators(df, atr_period, atr_baseline, hold_bars, stop_lookback)

    is_monday = ind["is_monday"] > 0.5
    weak_prev_week = ind["prev_weekly_return"] < 0
    high_vol_regime = ind["atr"] > ind["atr_median_baseline"]

    entries = (is_monday & weak_prev_week & high_vol_regime).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    low = df["low"]
    struct_stop = ind["structure_stop"]

    entry_idx = np.flatnonzero(entries.to_numpy())
    for i in entry_idx:
        stop_level = struct_stop.iloc[i]
        exit_i = None
        limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, limit + 1):
            if not np.isnan(stop_level) and low.iloc[j] < stop_level:
                exit_i = j
                break
        if exit_i is None:
            exit_i = limit
        if exit_i < n:
            exits.iloc[exit_i] = True

    return entries, exits