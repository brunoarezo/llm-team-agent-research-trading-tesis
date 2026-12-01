import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),   # 0=lunes ... 4=viernes
    "hora_entrada": (0, 5, "int"),  # bucket de 4h dentro del día (0..5)
    "n_hold": (6, 24, "int"),       # barras de 4h que se mantiene la posición
    "n_stop": (3, 15, "int"),       # barras previas a la entrada para el mínimo de stop
}


def indicators(df, dia_entrada, hora_entrada, n_hold, n_stop):
    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    # Bucket de 4h dentro del día: robusto frente a desplazamientos de hora del bróker,
    # porque la división entera por 4 agrupa siempre las mismas 6 franjas del día.
    hour_bucket = pd.Series(df.index.hour // 4, index=df.index).astype(float)

    is_entry_slot = (
        (dow == float(dia_entrada)) & (hour_bucket == float(hora_entrada))
    ).astype(float)

    # Mínimo de las n_stop barras previas a la barra actual (sin mirar el futuro).
    stop_level_raw = df["low"].shift(1).rolling(window=n_stop, min_periods=n_stop).min()

    # Ese mínimo se fija en el momento de la entrada y se mantiene constante
    # durante toda la operación (forward-fill: solo usa información pasada).
    entry_mask = is_entry_slot.astype(bool)
    stop_level_at_entry = stop_level_raw.where(entry_mask)
    stop_level = stop_level_at_entry.ffill()

    entry_id = entry_mask.cumsum()
    bars_since_entry = df.groupby(entry_id).cumcount().astype(float)
    bars_since_entry = bars_since_entry.where(entry_id > 0, np.nan)

    out = pd.DataFrame(
        {
            "dow": dow,
            "hour_bucket": hour_bucket,
            "is_entry_slot": is_entry_slot,
            "stop_level": stop_level,
            "bars_since_entry": bars_since_entry,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_hold, n_stop):
    ind = indicators(df, dia_entrada, hora_entrada, n_hold, n_stop)

    entries = ind["is_entry_slot"].astype(bool)

    entry_id = entries.cumsum()
    has_trade = entry_id > 0
    bars_since_entry = ind["bars_since_entry"]

    exit_hold = has_trade & (bars_since_entry >= n_hold)
    exit_stop = has_trade & (bars_since_entry >= 1) & (df["close"] < ind["stop_level"])

    exits = (exit_hold | exit_stop).fillna(False).astype(bool)
    entries = entries.fillna(False).astype(bool)

    return entries, exits