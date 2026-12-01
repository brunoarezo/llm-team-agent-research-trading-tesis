import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (6, 10, "int"),
    "hora_fin": (10, 15, "int"),
    "n_asia": (4, 10, "int"),
    "umbral_debilidad": (0.05, 1.0, "float"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, hora_inicio, hora_fin, n_asia, umbral_debilidad, hold_bars):
    close = df["close"]
    hours = df.index.hour

    # Cierre de la barra previa al arranque de la ventana de fijación
    prev_close = close.shift(1)

    # Cierre de n_asia barras antes de esa barra previa (tramo asiático ya cerrado)
    asia_ref_close = close.shift(1 + n_asia)

    # Retorno porcentual de la sesión asiática ya cerrada, expresado en %
    asia_return_pct = (prev_close - asia_ref_close) / asia_ref_close * 100.0

    out = pd.DataFrame(index=df.index)
    out["hour"] = hours
    out["prev_close"] = prev_close
    out["asia_ref_close"] = asia_ref_close
    out["asia_return_pct"] = asia_return_pct
    out["umbral_debilidad"] = umbral_debilidad
    out["hora_inicio"] = hora_inicio
    out["hora_fin"] = hora_fin
    return out


def generate_signals(df, hora_inicio, hora_fin, n_asia, umbral_debilidad, hold_bars):
    ind = indicators(df, hora_inicio, hora_fin, n_asia, umbral_debilidad, hold_bars)

    hours = ind["hour"]
    asia_return_pct = ind["asia_return_pct"]

    is_start_bar = hours == hora_inicio
    direction_ok = asia_return_pct > -umbral_debilidad

    entries = (is_start_bar & direction_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    hour_array = hours.to_numpy()

    for pos in entry_positions:
        # Salida por fin de ventana de fijación: primera barra con hour == hora_fin
        # que cierre en o después de la barra de entrada.
        exit_pos_time = None
        limit = min(pos + hold_bars, n - 1)
        for j in range(pos, limit + 1):
            if hour_array[j] == hora_fin:
                exit_pos_time = j
                break

        if exit_pos_time is not None:
            exit_pos = exit_pos_time
        else:
            exit_pos = limit

        exits.iloc[exit_pos] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits