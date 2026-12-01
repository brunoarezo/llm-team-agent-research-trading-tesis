import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_day_start": (2, 4, "int"),   # 0=lunes ... 4=viernes; inicio del bloque de días de entrada
    "entry_day_span": (1, 2, "int"),    # cuántos días consecutivos desde entry_day_start forman entry_days
    "week_n": (6, 20, "int"),           # nº de barras 4h para medir el retorno previo (~ 1-3 días de 6 barras/día)
    "drawdown_max": (0.005, 0.04, "float"),  # caída mínima tolerada del retorno previo (huida a refugio)
    "hold_bars": (2, 12, "int"),        # nº de barras 4h que se mantiene la posición
}


def _entry_days_set(entry_day_start, entry_day_span):
    # Construye el conjunto de días de la semana (0=lunes..4=viernes) de longitud entry_day_span
    # comenzando en entry_day_start, recortado a días hábiles.
    days = []
    for i in range(entry_day_span):
        d = entry_day_start + i
        if d <= 4:
            days.append(d)
    if not days:
        days = [entry_day_start]
    return set(days)


def indicators(df, entry_day_start, entry_day_span, week_n, drawdown_max, hold_bars):
    close = df["close"]

    # Retorno de las últimas week_n barras cerradas, sin mirar la barra actual (shift(1)).
    past_close = close.shift(1)
    ref_close = close.shift(1 + week_n)
    week_return = (past_close - ref_close) / ref_close

    weekday = pd.Series(df.index.dayofweek, index=df.index)

    entry_days = _entry_days_set(entry_day_start, entry_day_span)
    is_entry_day = weekday.isin(entry_days).astype(float)

    out = pd.DataFrame(index=df.index)
    out["week_return"] = week_return
    out["weekday"] = weekday.astype(float)
    out["is_entry_day"] = is_entry_day
    out["drawdown_ok"] = (week_return >= -drawdown_max).astype(float)
    return out


def generate_signals(df, entry_day_start, entry_day_span, week_n, drawdown_max, hold_bars):
    ind = indicators(df, entry_day_start, entry_day_span, week_n, drawdown_max, hold_bars)

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    entry_days = _entry_days_set(entry_day_start, entry_day_span)
    is_entry_day = weekday.isin(entry_days)

    # Solo la primera barra de 4h del día de entrada dispara la señal (no todas las barras del día).
    day_key = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = day_key != day_key.shift(1)

    drawdown_ok = ind["drawdown_ok"] == 1.0

    entries = (is_entry_day & is_first_bar_of_day & drawdown_ok).fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_pos = idx_pos[entries.values]

    exits = pd.Series(False, index=df.index)
    exit_positions = entry_pos + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits