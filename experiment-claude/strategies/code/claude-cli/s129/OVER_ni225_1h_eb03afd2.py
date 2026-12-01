import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (13, 18, "int"),
    "hora_apertura": (6, 12, "int"),
    "hold_max": (10, 60, "int"),
}


def _sesion_overnight_state(df, hora_cierre, hora_apertura, hold_max):
    """
    Recorre las barras en orden causal (solo hacia adelante) y determina:
      - la hora del día de cada barra,
      - la barra de entrada: última barra cerrada antes de hora_cierre
        (hora == hora_cierre - 1), un único disparo mientras no haya
        posición abierta,
      - la barra de salida: primera barra con hora == hora_apertura tras
        una entrada, o salida forzosa si pasan >= hold_max barras sin
        alcanzarla (fines de semana / festivos),
      - cuántas barras han transcurrido desde la última entrada.
    No usa ninguna barra futura: en cada iteración i solo se lee el estado
    acumulado hasta i.
    """
    n = len(df)
    hours = df.index.hour.to_numpy()

    entry_hour = (hora_cierre - 1) % 24

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    bars_since_entry = np.full(n, np.nan)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if hours[i] == entry_hour:
                entries[i] = True
                in_position = True
                entry_idx = i
                bars_since_entry[i] = 0.0
        else:
            elapsed = i - entry_idx
            bars_since_entry[i] = float(elapsed)
            if hours[i] == hora_apertura:
                exits[i] = True
                in_position = False
            elif elapsed >= hold_max:
                # salida forzosa: no se alcanzó la reapertura en hold_max barras
                exits[i] = True
                in_position = False

    return hours, entries, exits, bars_since_entry


def indicators(df, hora_cierre, hora_apertura, hold_max):
    hours, entries, exits, bars_since_entry = _sesion_overnight_state(
        df, hora_cierre, hora_apertura, hold_max
    )

    entry_hour = (hora_cierre - 1) % 24
    dist_a_cierre = (entry_hour - hours) % 24
    dist_a_apertura = (hora_apertura - hours) % 24

    out = pd.DataFrame(
        {
            "hora": hours,
            "dist_a_cierre": dist_a_cierre,
            "dist_a_apertura": dist_a_apertura,
            "barras_desde_entrada": bars_since_entry,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_apertura, hold_max):
    _, entries_arr, exits_arr, _ = _sesion_overnight_state(
        df, hora_cierre, hora_apertura, hold_max
    )
    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits