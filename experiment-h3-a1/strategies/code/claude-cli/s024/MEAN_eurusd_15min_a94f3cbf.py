import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (2, 12, "int"),
    "umbral": (0.02, 0.40, "float"),
    "hold": (1, 8, "int"),
    "hora_fix_utc": (13, 18, "int"),
}


def indicators(df, w, umbral, hold, hora_fix_utc):
    close = df["close"]

    # Retorno acumulado en las w barras previas a cada barra (usa solo pasado)
    ret_to_fix = close / close.shift(w) - 1.0

    # Nivel de referencia = cierre w barras atrás (close_(fix - w))
    level_pre_fix = close.shift(w)

    # Barra que CIERRA exactamente en el fixing: si el índice marca el inicio
    # de la barra, la barra que cierra a las hora_fix_utc:00 abre a
    # (hora_fix_utc - 1):45.
    target_open_hour = (hora_fix_utc - 1) % 24
    is_fix_bar = (df.index.hour == target_open_hour) & (df.index.minute == 45)

    out = pd.DataFrame(index=df.index)
    out["ret_to_fix"] = ret_to_fix
    out["level_pre_fix"] = level_pre_fix
    out["is_fix_bar"] = is_fix_bar.astype(float)
    return out


def generate_signals(df, w, umbral, hold, hora_fix_utc):
    ind = indicators(df, w, umbral, hold, hora_fix_utc)
    close = df["close"]
    n = len(df)

    umbral_frac = umbral / 100.0

    is_fix_bar = ind["is_fix_bar"] > 0.5
    ret_ok = ind["ret_to_fix"] < -umbral_frac
    ret_ok = ret_ok.fillna(False)

    # Señal en la barra de fixing ya cerrada: euro vendido de forma anómala
    # hacia el fixing -> entrada larga (se ejecutará en la apertura de la
    # barra siguiente, según la convención del motor de backtest).
    fix_signal = (is_fix_bar & ret_ok).fillna(False)

    close_vals = close.values
    fix_signal_vals = fix_signal.values
    level_vals = ind["level_pre_fix"].values

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (not np.isnan(entry_level)) and (close_vals[i] >= entry_level)
            if bars_held >= hold or recovered:
                exits_vals[i] = True
                in_position = False

        if (not in_position) and fix_signal_vals[i]:
            entries_vals[i] = True
            in_position = True
            entry_idx = i
            entry_level = level_vals[i]

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)
    return entries, exits