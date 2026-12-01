import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_rango": (1, 4, "int"),
    "margen_pct": (0.0003, 0.005, "float"),
    "rango_max_pct": (0.01, 0.05, "float"),
    "hold_barras": (1, 5, "int"),
}


def _day_key(index):
    # Clave de día UTC para cada timestamp (asume index tz-naive en UTC o tz-aware).
    return index.floor("D")


def indicators(df, barras_rango, margen_pct, rango_max_pct, hold_barras):
    barras_rango = int(barras_rango)
    hold_barras = int(hold_barras)

    day = _day_key(df.index)
    day_codes = day.values

    n = len(df)
    bar_in_day = np.zeros(n, dtype=int)
    range_high = np.full(n, np.nan)
    range_low = np.full(n, np.nan)

    # Recorremos barra a barra acumulando el rango de apertura del día
    # SOLO con información hasta la barra actual (sin mirar el futuro).
    current_day = None
    count_in_day = 0
    running_high = np.nan
    running_low = np.nan

    for i in range(n):
        d = day_codes[i]
        if d != current_day:
            current_day = d
            count_in_day = 0
            running_high = np.nan
            running_low = np.nan

        count_in_day += 1
        bar_in_day[i] = count_in_day

        if count_in_day <= barras_rango:
            h = df["high"].iloc[i]
            l = df["low"].iloc[i]
            running_high = h if np.isnan(running_high) else max(running_high, h)
            running_low = l if np.isnan(running_low) else min(running_low, l)

        # El rango de apertura queda fijado (congelado) una vez completadas
        # las barras_rango primeras barras del día; antes de eso se reporta
        # el valor parcial acumulado hasta la barra actual (no futuro).
        range_high[i] = running_high
        range_low[i] = running_low

    range_high_s = pd.Series(range_high, index=df.index)
    range_low_s = pd.Series(range_low, index=df.index)
    range_amp_pct = (range_high_s - range_low_s) / df["close"]

    breakout_level = range_high_s * (1.0 + margen_pct)
    close_vs_breakout = df["close"] / breakout_level - 1.0

    bar_in_day_s = pd.Series(bar_in_day, index=df.index)

    out = pd.DataFrame({
        "range_high": range_high_s,
        "range_low": range_low_s,
        "range_amp_pct": range_amp_pct,
        "breakout_level": breakout_level,
        "close_vs_breakout": close_vs_breakout,
        "bar_in_day": bar_in_day_s,
    }, index=df.index)

    return out


def generate_signals(df, barras_rango, margen_pct, rango_max_pct, hold_barras):
    barras_rango = int(barras_rango)
    hold_barras = int(hold_barras)

    ind = indicators(df, barras_rango, margen_pct, rango_max_pct, hold_barras)

    day = _day_key(df.index)
    day_codes = day.values
    n = len(df)

    close = df["close"].values
    range_high = ind["range_high"].values
    range_amp_pct = ind["range_amp_pct"].values
    breakout_level = ind["breakout_level"].values
    bar_in_day = ind["bar_in_day"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Precalculamos el índice de la última barra de cada día (para salida de fin de día).
    last_bar_of_day = np.zeros(n, dtype=int)
    current_day = None
    start_idx = 0
    for i in range(n):
        d = day_codes[i]
        if d != current_day:
            if current_day is not None:
                last_bar_of_day[start_idx:i] = i - 1
            current_day = d
            start_idx = i
    last_bar_of_day[start_idx:n] = n - 1

    current_day = None
    already_entered_today = False
    in_position = False
    entry_idx = -1

    for i in range(n):
        d = day_codes[i]
        if d != current_day:
            current_day = d
            already_entered_today = False
            # Si venía en posición abierta de un día anterior, se fuerza
            # la salida en la última barra de ese día (manejado abajo al
            # momento de abrir posición; aquí solo reseteamos el flag diario).

        rng_high = range_high[i]
        rng_amp = range_amp_pct[i]
        bidx = bar_in_day[i]

        # Gestión de salida si estamos en posición (evaluado antes de buscar nueva entrada).
        if in_position:
            bars_held = i - entry_idx
            is_last_bar_of_entry_day = (i == last_bar_of_day[entry_idx])
            failed_breakout = close[i] < range_high[i] if not np.isnan(range_high[i]) else False

            exit_now = False
            if bars_held >= hold_barras:
                exit_now = True
            if is_last_bar_of_entry_day:
                exit_now = True
            if failed_breakout:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                continue

        if in_position:
            continue

        # Solo se puede entrar después de que el rango de apertura está
        # completamente formado (barras posteriores a barras_rango) y
        # dentro del mismo día UTC, y solo una vez por día.
        if already_entered_today:
            continue
        if bidx <= barras_rango:
            continue
        if np.isnan(rng_high) or np.isnan(rng_amp):
            continue
        if rng_amp >= rango_max_pct:
            continue

        level = breakout_level[i]
        if np.isnan(level):
            continue

        if close[i] > level:
            entries[i] = True
            already_entered_today = True
            in_position = True
            entry_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s