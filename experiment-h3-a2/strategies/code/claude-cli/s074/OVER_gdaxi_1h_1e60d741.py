import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (14, 19, "int"),
    "hold_bars": (5, 20, "int"),
    "max_hold": (10, 40, "int"),
}


def indicators(df, entry_hour, hold_bars, max_hold):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx).astype(float)
    dayofweek = pd.Series(idx.dayofweek, index=idx).astype(float)

    is_entry_hour = (hour == float(entry_hour)).astype(float)
    is_mon_thu = (dayofweek <= 3.0).astype(float)  # lunes(0)-jueves(3), excluye viernes(4)
    entry_window = is_entry_hour * is_mon_thu

    effective_hold = float(min(int(hold_bars), int(max_hold)))
    effective_hold_series = pd.Series(effective_hold, index=idx)

    out = pd.DataFrame(
        {
            "hour": hour,
            "dayofweek": dayofweek,
            "entry_window": entry_window,
            "effective_hold_bars": effective_hold_series,
        },
        index=idx,
    )
    return out


def generate_signals(df, entry_hour, hold_bars, max_hold):
    ind = indicators(df, entry_hour, hold_bars, max_hold)

    entries = (ind["entry_window"] > 0.5).fillna(False)

    # La salida ocurre 'hold_bars' barras después de la entrada (la primera
    # barra completa tras la reapertura europea). Si max_hold es menor que
    # hold_bars, se fuerza el cierre antes (caso festivos / hold excesivo).
    effective_hold = max(1, min(int(hold_bars), int(max_hold)))

    # shift(n) con n>0 es causal: en la barra t solo mira si hubo una entrada
    # n barras atrás (t - n), nunca información futura.
    exits = entries.shift(effective_hold).fillna(False).astype(bool)
    entries = entries.astype(bool)

    return entries, exits