import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ventana": (8, 30, "int"),
    "umbral_entrada": (0.28, 0.55, "float"),
    "umbral_salida": (0.03, 0.28, "float"),
    "hold_max": (8, 35, "int"),
}


def indicators(df, n_ventana, umbral_entrada, umbral_salida, hold_max):
    low = df["low"]
    close = df["close"]
    low_prev = low.shift(1)

    barrido = low < low_prev
    recuperado = close > low_prev
    b = (barrido & recuperado).astype(float)
    b.iloc[0] = 0.0
    b = b.fillna(0.0)

    cuota = b.rolling(window=n_ventana, min_periods=n_ventana).sum() / n_ventana

    out = pd.DataFrame(index=df.index)
    out["b"] = b
    out["cuota"] = cuota
    return out


def generate_signals(df, n_ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df, n_ventana, umbral_entrada, umbral_salida, hold_max)
    cuota = ind["cuota"]

    n = len(df)
    idx = df.index

    if hasattr(idx, "hour"):
        hora = idx.hour.to_numpy()
    else:
        hora = np.zeros(n, dtype=int)

    cuota_vals = cuota.to_numpy()
    valid = ~np.isnan(cuota_vals)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    # pending deferred actions due to hora == 0
    pending_entry = False
    pending_exit = False

    for i in range(n):
        h = hora[i]

        # Resolve pending exit first (deferred close), independent of entry processing
        if pending_exit and h != 0:
            exits[i] = True
            in_position = False
            entry_idx = -1
            pending_exit = False
            pending_entry = False
            continue

        # Resolve pending entry (deferred open)
        if pending_entry and h != 0 and not in_position:
            entries[i] = True
            in_position = True
            entry_idx = i
            pending_entry = False
            continue

        if not in_position:
            if valid[i] and cuota_vals[i] >= umbral_entrada:
                if h != 0:
                    entries[i] = True
                    in_position = True
                    entry_idx = i
                else:
                    # señal en hora 0: no se abre y no se arrastra
                    pass
        else:
            bars_held = i - entry_idx
            cond_salida = valid[i] and cuota_vals[i] <= umbral_salida
            cond_tiempo = bars_held >= hold_max
            if cond_salida or cond_tiempo:
                if h != 0:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                else:
                    pending_exit = True

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits