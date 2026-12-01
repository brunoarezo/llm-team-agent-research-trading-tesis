import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_weeks": (1, 6, "int"),
    "m_trail": (3, 15, "int"),
    "hold_mult": (2, 8, "int"),
}


def _week_id(index):
    # Identificador de semana de broker: año ISO + semana ISO.
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, k_weeks, m_trail, hold_mult):
    week_id = _week_id(df.index)
    week_id_s = pd.Series(week_id.values, index=df.index)

    # Maximo de high y minimo de low por cada semana de broker.
    week_high = df["high"].groupby(week_id_s).transform("max")
    week_low = df["low"].groupby(week_id_s).transform("max") * 0 + df["low"].groupby(week_id_s).transform("min")

    # Series por-semana (una fila por semana) para construir el techo de
    # las k_weeks semanas completas anteriores, sin usar la semana en curso.
    week_high_unique = df["high"].groupby(week_id_s).max()
    week_ids_unique = week_high_unique.index

    # Techo movil de las k_weeks semanas completas previas, indexado por week_id.
    rolling_week_ceiling = week_high_unique.rolling(window=k_weeks, min_periods=k_weeks).max()
    # Desplazamos una posicion: para la semana actual, el valor valido es el
    # calculado hasta la semana anterior (no incluye la semana en curso).
    prior_week_ceiling = rolling_week_ceiling.shift(1)

    ceiling_map = prior_week_ceiling.to_dict()
    week_ceiling_per_bar = week_id_s.map(ceiling_map)
    week_ceiling_per_bar.index = df.index

    # Trailing stop: minimo de los low de las ultimas m_trail barras (incluye la actual).
    trailing_low = df["low"].rolling(window=m_trail, min_periods=m_trail).min()

    out = pd.DataFrame(index=df.index)
    out["week_ceiling"] = week_ceiling_per_bar
    out["trailing_low"] = trailing_low
    out["close"] = df["close"]
    out["is_midnight"] = (df.index.hour == 0) & (df.index.minute == 0)
    return out


def generate_signals(df, k_weeks, m_trail, hold_mult):
    ind = indicators(df, k_weeks, m_trail, hold_mult)

    close = df["close"]
    week_ceiling = ind["week_ceiling"]
    trailing_low = ind["trailing_low"]
    is_midnight = ind["is_midnight"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_v = close.to_numpy()
    ceiling_v = week_ceiling.to_numpy()
    trail_v = trailing_low.to_numpy()

    hold_bars = int(hold_mult * m_trail)

    in_position = False
    entry_idx = -1
    pending_exit = False  # salida pendiente porque cayo en barra 00:00

    for i in range(n):
        if is_midnight[i]:
            # La barra 00:00 del broker no es operable: ni entra ni sale aqui,
            # salvo que haya una salida pendiente de la barra anterior.
            if pending_exit and in_position:
                exits[i] = True
                in_position = False
                pending_exit = False
            continue

        if in_position:
            cond_trail = (not np.isnan(trail_v[i])) and close_v[i] < trail_v[i]
            cond_hold = (i - entry_idx) >= hold_bars
            if cond_trail or cond_hold:
                exits[i] = True
                in_position = False
            continue
        else:
            if pending_exit:
                pending_exit = False

        if not np.isnan(ceiling_v[i]) and close_v[i] > ceiling_v[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    # Segunda pasada para manejar correctamente el caso en que la condicion de
    # salida se cumple exactamente en la barra 00:00: como esa barra se salta
    # arriba (continue sin evaluar salida), hay que detectarlo explicitamente.
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    in_position = False
    entry_idx = -1
    deferred_exit = False

    for i in range(n):
        if is_midnight[i]:
            if deferred_exit and in_position:
                exits[i] = True
                in_position = False
                deferred_exit = False
            continue

        if in_position:
            cond_trail = (not np.isnan(trail_v[i])) and close_v[i] < trail_v[i]
            cond_hold = (i - entry_idx) >= hold_bars
            if cond_trail or cond_hold:
                exits[i] = True
                in_position = False
            continue

        if not np.isnan(ceiling_v[i]) and close_v[i] > ceiling_v[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s