import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_push": (3, 25, "int"),
    "gap_min": (2, 6, "int"),
    "w_gap": (6, 40, "int"),
    "hold": (5, 50, "int"),
    "w_stop": (2, 18, "int"),
}


def indicators(df, w_push, gap_min, w_gap, hold, w_stop):
    close = df["close"]

    # L[k] = maximo de close[k-w_push .. k-1] (estrictamente previo, sin usar barra actual)
    level = close.shift(1).rolling(window=w_push, min_periods=w_push).max()

    # Quiebre en la barra k: close[k] > L[k]
    is_breakout = close > level

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["is_breakout"] = is_breakout.astype(float)
    return out


def generate_signals(df, w_push, gap_min, w_gap, hold, w_stop):
    close = df["close"].values
    n = len(close)

    level = pd.Series(close).shift(1).rolling(window=w_push, min_periods=w_push).max().values
    is_breakout = close > level  # bool array, NaN level -> False

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # hora del broker, para filtrar barras de medianoche
    if hasattr(df.index, "hour"):
        hours = df.index.hour
    else:
        hours = pd.DatetimeIndex(df.index).hour

    position_open = False
    entry_idx = -1

    for t in range(n):
        # --- gestion de salida si hay posicion abierta ---
        if position_open:
            bars_since_entry = t - entry_idx
            stop_triggered = False
            if t >= 1 and t - w_stop >= 0:
                window_min = np.min(close[t - w_stop:t])
                if close[t] < window_min:
                    stop_triggered = True
            time_triggered = bars_since_entry >= hold

            if stop_triggered or time_triggered:
                if hours[t] == 0:
                    # posponer cierre a la barra siguiente (04:00), se marca para cerrar ahi
                    # buscamos la siguiente barra disponible
                    if t + 1 < n:
                        exits[t + 1] = True
                        position_open = False
                        entry_idx = -1
                    else:
                        # no hay barra siguiente, cerramos aqui como fallback
                        exits[t] = True
                        position_open = False
                        entry_idx = -1
                else:
                    exits[t] = True
                    position_open = False
                    entry_idx = -1
            continue  # no evaluar entrada en la misma barra en que hay posicion abierta

        # --- evaluacion de entrada ---
        if w_gap <= gap_min:
            continue

        if not is_breakout[t]:
            continue

        if math.isnan(level[t]):
            continue

        if hours[t] == 0:
            continue  # señal en medianoche se ignora, no se arrastra

        # buscar p mas reciente en [t-w_gap, t-gap_min] que sea quiebre
        lo = max(0, t - w_gap)
        hi = t - gap_min
        if hi < lo:
            continue

        p_found = -1
        for p in range(hi, lo - 1, -1):
            if p < 0:
                break
            if math.isnan(level[p]):
                continue
            if is_breakout[p]:
                p_found = p
                break

        if p_found == -1:
            continue

        p = p_found
        lp = level[p]
        close_p = close[p]

        if math.isnan(lp):
            continue

        # condicion (3): existe j en [p+1, t-1] con close[j] < close_p (devolucion parcial)
        # condicion (4): ninguna j en [p+1, t-1] con close[j] < lp (nivel roto nunca perdido)
        if p + 1 > t - 1:
            # no hay barras intermedias, no puede haber pausa
            continue

        segment = close[p + 1:t]  # indices p+1 .. t-1
        had_pullback = np.any(segment < close_p)
        level_lost = np.any(segment < lp)

        if had_pullback and not level_lost:
            entries[t] = True
            position_open = True
            entry_idx = t

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)