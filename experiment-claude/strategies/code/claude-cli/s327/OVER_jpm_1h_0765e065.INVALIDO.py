import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (13, 17, "int"),    # hora (0-23) de la última barra de la sesión regular (cierre ~16:00 ET)
    "exit_hour": (8, 12, "int"),      # hora (0-23) de la primera barra de la sesión regular siguiente (apertura ~9:30 ET)
    "n_atr": (5, 30, "int"),          # ventana del ATR actual
    "n_ref": (10, 60, "int"),         # ventana de referencia histórica del ATR
    "q_max": (1.0, 3.0, "float"),     # múltiplo máximo del ATR de referencia para permitir la entrada
}


def indicators(df, entry_hour, exit_hour, n_atr, n_ref, q_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # Referencia histórica del ATR calculada SOLO con información pasada:
    # se excluye la barra actual usando shift(1) antes del rolling.
    atr_ref = atr.shift(1).rolling(window=n_ref, min_periods=n_ref).mean()

    threshold = q_max * atr_ref

    hour_of_day = pd.Series(df.index.hour, index=df.index)

    is_entry_hour = hour_of_day == entry_hour
    is_exit_hour = hour_of_day == exit_hour

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["threshold"] = threshold
    out["hour_of_day"] = hour_of_day
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_exit_hour"] = is_exit_hour.astype(float)

    return out


def generate_signals(df, entry_hour, exit_hour, n_atr, n_ref, q_max):
    ind = indicators(df, entry_hour, exit_hour, n_atr, n_ref, q_max)

    atr = ind["atr"]
    atr_ref = ind["atr_ref"]
    threshold = ind["threshold"]

    valid = atr.notna() & atr_ref.notna()

    is_entry_hour = ind["is_entry_hour"] == 1.0
    is_exit_hour = ind["is_exit_hour"] == 1.0

    not_panic = atr < threshold

    entries = is_entry_hour & valid & not_panic
    exits = is_exit_hour

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits