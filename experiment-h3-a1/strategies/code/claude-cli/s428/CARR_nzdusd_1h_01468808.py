import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (10, 22, "int"),
    "exit_hour": (19, 23, "int"),
    "require_prior_down": (0, 1, "int"),
}


def indicators(df, entry_hour, exit_hour, require_prior_down):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)  # miércoles = 2

    is_wednesday = (dow == 2).astype(int)
    is_entry_hour = (hour == entry_hour).astype(int)
    is_exit_hour = (hour == exit_hour).astype(int)

    close_24h_ago = df["close"].shift(24)
    down_vs_24h = (df["close"] < close_24h_ago).astype(int)

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["dow"] = dow
    out["is_wednesday"] = is_wednesday
    out["is_entry_hour"] = is_entry_hour
    out["is_exit_hour"] = is_exit_hour
    out["close_24h_ago"] = close_24h_ago
    out["down_vs_24h"] = down_vs_24h
    return out


def generate_signals(df, entry_hour, exit_hour, require_prior_down):
    ind = indicators(df, entry_hour, exit_hour, require_prior_down)

    idx = df.index
    is_wed = ind["is_wednesday"] == 1
    is_entry_h = ind["is_entry_hour"] == 1
    is_exit_h = ind["is_exit_hour"] == 1

    entries = is_wed & is_entry_h
    if require_prior_down == 1:
        valid_prior = ind["close_24h_ago"].notna()
        entries = entries & valid_prior & (ind["down_vs_24h"] == 1)

    exits_scheduled = is_wed & is_exit_h

    # Fecha calendario (solo la parte de día) para agrupar por "miércoles"
    day_key = pd.Series(idx.date, index=idx)

    entries = entries.copy()
    exits = pd.Series(False, index=idx)

    # Días (miércoles) donde hubo entrada
    wed_days_with_entry = day_key[entries].unique()

    for d in wed_days_with_entry:
        day_mask = (day_key == d).values
        day_positions = np.where(day_mask)[0]
        if len(day_positions) == 0:
            continue

        # Posición de la salida programada en ese miércoles
        exit_mask_day = exits_scheduled.values & day_mask
        exit_positions = np.where(exit_mask_day)[0]

        entry_mask_day = entries.values & day_mask
        entry_positions = np.where(entry_mask_day)[0]
        if len(entry_positions) == 0:
            continue
        first_entry_pos = entry_positions[0]

        if len(exit_positions) > 0:
            # Usar la primera barra de salida programada que sea posterior a la entrada
            candidates = exit_positions[exit_positions > first_entry_pos]
            if len(candidates) > 0:
                exit_pos = candidates[0]
            else:
                exit_pos = day_positions[-1]
        else:
            # No existe la barra de exit_hour ese día: usar la última barra disponible del día
            exit_pos = day_positions[-1]

        if exit_pos > first_entry_pos:
            exits.iloc[exit_pos] = True
        else:
            # Si por algún motivo la última barra coincide o es anterior a la entrada,
            # no forzar salida en la misma barra de entrada; usar la última barra del día.
            fallback_pos = day_positions[-1]
            if fallback_pos > first_entry_pos:
                exits.iloc[fallback_pos] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits