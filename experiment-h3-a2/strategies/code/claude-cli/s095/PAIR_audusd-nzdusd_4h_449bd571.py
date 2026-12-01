import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Log-spread alineado por barra (pandas alinea por índice de fecha)
    spread = log_a - log_b

    mean = spread.rolling(lookback, min_periods=lookback).mean()

    # "ATR" del spread: media móvil de la variación absoluta barra a barra
    dev = spread.diff().abs().rolling(lookback, min_periods=lookback).mean()
    dev_safe = dev.replace(0.0, np.nan)

    zscore = (spread - mean) / dev_safe
    spread_prev = spread.shift(1)

    return pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "dev": dev,
            "zscore": zscore,
            "spread_prev": spread_prev,
        }
    )


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max)

    z = ind["zscore"]
    spread = ind["spread"]
    spread_prev = ind["spread_prev"]

    # Condiciones crudas de entrada: dislocación + giro del spread (confirmación)
    raw_long_entry = (z < -entry_z) & (spread > spread_prev)
    raw_short_entry = (z > entry_z) & (spread < spread_prev)

    # Condiciones crudas de salida por reversión a la media (o sobrepaso al lado contrario)
    raw_long_exit_z = z > -exit_z
    raw_short_exit_z = z < exit_z

    valid = z.notna().values
    rle = raw_long_entry.fillna(False).values
    rse = raw_short_entry.fillna(False).values
    rlx = raw_long_exit_z.fillna(False).values
    rsx = raw_short_exit_z.fillna(False).values

    n = len(ind)
    idx = ind.index
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        if not valid[i]:
            continue

        long_exit_sig = False
        short_exit_sig = False

        if position == 1:
            bars_held += 1
            # Se sale por reversión, por tiempo máximo, o de forma FORZADA
            # si la barra ya cumple la condición cruda contraria: así el giro
            # directo de un extremo a otro cierra la posición en la misma
            # barra en que se habilitaría la entrada opuesta.
            if rlx[i] or bars_held >= hold_max or rse[i]:
                long_exit_sig = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if rsx[i] or bars_held >= hold_max or rle[i]:
                short_exit_sig = True
                position = 0
                bars_held = 0

        long_entry_sig = False
        short_entry_sig = False
        if position == 0:
            if rle[i] and not rse[i]:
                long_entry_sig = True
                position = 1
                bars_held = 0
            elif rse[i] and not rle[i]:
                short_entry_sig = True
                position = -1
                bars_held = 0

        entries_long[i] = long_entry_sig
        exits_long[i] = long_exit_sig
        entries_short[i] = short_entry_sig
        exits_short[i] = short_exit_sig

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short