import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_p": (10, 16, "int"),
    "p_min": (0.45, 0.55, "float"),
    "hold_max": (22, 28, "int"),
}

FLOOR_LOOKBACK = 14  # literal fijo, no es parametro


def indicators(df, n_p, p_min, hold_max):
    close = df["close"]
    high = df["high"]

    # Predicado por barra: cierre por encima del maximo de la barra anterior
    beats_prev_high = (close > high.shift(1)).astype(float)

    # P(t) = proporcion sobre la ventana de n_p barras CERRADAS que terminan en t
    P = beats_prev_high.rolling(window=n_p, min_periods=n_p).mean()

    out = pd.DataFrame(index=df.index)
    out["beats_prev_high"] = beats_prev_high
    out["P"] = P
    out["p_min"] = p_min
    return out


def generate_signals(df, n_p, p_min, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_p, p_min, hold_max)
    P = ind["P"]

    # Cruce al alza del umbral: P(t) >= p_min y P(t-1) < p_min
    P_prev = P.shift(1)
    cross_up = (P >= p_min) & (P_prev < p_min)
    cross_up = cross_up.fillna(False)

    is_midnight = df.index.hour == 0

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    pending_entry_t = None  # indice de la barra senal (t), esperando ejecucion
    floor_level = None
    entry_bar_idx = None

    for i in range(n):
        idx = df.index[i]

        if not position_open:
            if pending_entry_t is not None:
                # Hay una senal viva esperando apertura operable (regla de medianoche)
                if not is_midnight[i]:
                    # Verificar primero si la condicion de salida ya se cumple en esta apertura
                    # suelo fijo calculado con las FLOOR_LOOKBACK cierres anteriores a la barra de entrada
                    lookback_end = pending_entry_t  # barra t (senal), entrada seria aqui
                    start = lookback_end - FLOOR_LOOKBACK + 1
                    if start >= 0:
                        window_closes = close.iloc[start:lookback_end + 1]
                        candidate_floor = window_closes.min()
                    else:
                        candidate_floor = None

                    # Condicion de cancelacion: si la apertura de entrada ya satisface
                    # la condicion de salida (cierre de esa barra por debajo del suelo).
                    # Se evalua con el cierre de la propia barra de ejecucion.
                    cancel = False
                    if candidate_floor is not None:
                        if close.iloc[i] < candidate_floor:
                            cancel = True

                    if cancel:
                        pending_entry_t = None
                    else:
                        if candidate_floor is not None:
                            entries.iloc[i] = True
                            position_open = True
                            floor_level = candidate_floor
                            entry_bar_idx = i
                        pending_entry_t = None
                # si es medianoche, la senal sigue viva, no se ejecuta aqui
            else:
                if cross_up.iloc[i]:
                    # Senal se forma en la barra t = idx actual
                    # Se ejecuta en la apertura de la primera barra operable posterior a t
                    pending_entry_t = i
        else:
            # Posicion abierta: evaluar salida
            if not is_midnight[i]:
                bars_held = i - entry_bar_idx
                stop_hit = close.iloc[i] < floor_level
                time_hit = bars_held >= hold_max

                if stop_hit or time_hit:
                    exits.iloc[i] = True
                    position_open = False
                    floor_level = None
                    entry_bar_idx = None
            # si es medianoche, se calcula pero no se ejecuta; se posterga
            else:
                # Se evalua la condicion pero no se ejecuta; queda pendiente para
                # la primera barra operable posterior (manejado naturalmente al
                # no marcar exit aqui y revisarlo de nuevo en la siguiente barra,
                # pero hold_max por conteo de barras sigue incluyendo esta barra
                # de medianoche segun el enunciado "conteo de barras" se calcula
                # en toda barra, solo la EJECUCION se posterga).
                bars_held = i - entry_bar_idx
                stop_hit = close.iloc[i] < floor_level
                time_hit = bars_held >= hold_max
                if stop_hit or time_hit:
                    # marcar pendiente de ejecucion en la siguiente barra operable
                    # buscamos la siguiente barra no-medianoche
                    j = i + 1
                    while j < n and is_midnight[j]:
                        j += 1
                    if j < n:
                        exits.iloc[j] = True
                    position_open = False
                    floor_level = None
                    entry_bar_idx = None

    return entries, exits