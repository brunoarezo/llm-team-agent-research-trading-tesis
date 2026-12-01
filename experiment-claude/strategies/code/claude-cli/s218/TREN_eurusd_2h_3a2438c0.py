import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ruptura": (60, 120, "int"),
    "retroceso_pct": (0.8, 2.0, "float"),
    "hold_max": (100, 400, "int"),
}


def indicators(df, n_ruptura, retroceso_pct, hold_max):
    close = df["close"]

    # Máximo de los cierres de las N barras previas (excluye la barra actual)
    max_n_prev = close.shift(1).rolling(window=n_ruptura, min_periods=n_ruptura).max()

    # Distancia porcentual del cierre actual respecto a ese máximo previo
    dist_ruptura_pct = (close - max_n_prev) / max_n_prev * 100.0

    out = pd.DataFrame(index=df.index)
    out["max_n_prev"] = max_n_prev
    out["dist_ruptura_pct"] = dist_ruptura_pct
    return out


def generate_signals(df, n_ruptura, retroceso_pct, hold_max):
    close = df["close"]
    ind = indicators(df, n_ruptura, retroceso_pct, hold_max)
    max_n_prev = ind["max_n_prev"]

    # Señal cruda de ruptura: cierre supera el máximo de las N barras previas
    breakout = (close > max_n_prev) & max_n_prev.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf

    close_vals = close.values
    breakout_vals = breakout.values
    factor = 1.0 - retroceso_pct / 100.0

    for i in range(n):
        if not in_position:
            if breakout_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                running_max_close = close_vals[i]
        else:
            # Actualizar máximo de cierres desde la entrada (incluida la barra actual)
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            bars_held = i - entry_idx
            trailing_stop_hit = close_vals[i] < running_max_close * factor
            time_stop_hit = bars_held >= hold_max

            if trailing_stop_hit or time_stop_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                running_max_close = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits