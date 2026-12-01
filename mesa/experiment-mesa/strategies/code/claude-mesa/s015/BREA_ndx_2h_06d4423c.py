import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_hl": (2, 6, "int"),
    "w_wait": (4, 10, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_hl, w_wait, hold_max):
    n = len(df)
    low = df["low"].values
    high = df["high"].values
    close = df["close"].values

    chain_end = np.zeros(n, dtype=bool)
    roof = np.full(n, np.nan)
    chain_low = np.full(n, np.nan)

    for t in range(n_hl, n):
        ok = True
        for i in range(n_hl - 1):
            if not (low[t - i] > low[t - i - 1]):
                ok = False
                break
        if not ok:
            continue
        c = t - n_hl
        r = high[c]
        start = t - n_hl + 1
        if np.any(high[start:t + 1] > r):
            continue
        chain_end[t] = True
        roof[t] = r
        chain_low[t] = np.min(low[start:t + 1])

    hour = df.index.hour

    # brk_level: roof anclado propagado hacia delante dentro de la ventana w_wait,
    # desde la cadena activa mas reciente.
    brk_level = np.full(n, np.nan)
    chain_min_level = np.full(n, np.nan)
    chain_source = np.full(n, -1, dtype=int)

    active_t = -1
    for i in range(n):
        if chain_end[i]:
            active_t = i
        if active_t >= 0 and (i - active_t) <= w_wait:
            brk_level[i] = roof[active_t]
            chain_min_level[i] = chain_low[active_t]
            chain_source[i] = active_t
        else:
            active_t = -1

    out = pd.DataFrame(index=df.index)
    out["roof_level"] = brk_level
    out["chain_min_level"] = chain_min_level
    out["chain_end_flag"] = chain_end.astype(float)
    out["hour"] = hour
    out["close_minus_roof"] = df["close"].values - brk_level
    return out


def generate_signals(df, n_hl, w_wait, hold_max):
    n = len(df)
    ind = indicators(df, n_hl, w_wait, hold_max)
    close = df["close"].values
    hour = df.index.hour.values
    roof = ind["roof_level"].values
    chain_source = np.full(n, -1, dtype=int)

    # reconstruir chain_source (indice t de la cadena que origino cada nivel)
    low = df["low"].values
    high = df["high"].values
    chain_end = np.zeros(n, dtype=bool)
    roof_at = np.full(n, np.nan)
    chain_low_at = np.full(n, np.nan)
    for t in range(n_hl, n):
        ok = True
        for i in range(n_hl - 1):
            if not (low[t - i] > low[t - i - 1]):
                ok = False
                break
        if not ok:
            continue
        c = t - n_hl
        r = high[c]
        start = t - n_hl + 1
        if np.any(high[start:t + 1] > r):
            continue
        chain_end[t] = True
        roof_at[t] = r
        chain_low_at[t] = np.min(low[start:t + 1])

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    exit_target_idx = None  # indice de barra cuya apertura cierra la posicion
    position_entry_bar = None
    active_chain_low = None

    pending_break = False
    break_bar = None  # u: barra con close > R
    pending_t = None
    pending_R = None
    pending_chain_low = None

    for i in range(n):
        # --- gestion de salida si estamos en posicion ---
        if in_position:
            bars_held = i - position_entry_bar
            closed_below = close[i] < active_chain_low
            if closed_below or bars_held >= hold_max:
                exit_bar_idx = i + 1
                if exit_bar_idx < n:
                    if hour[exit_bar_idx] == 0:
                        exit_bar_idx2 = exit_bar_idx + 1
                        if exit_bar_idx2 < n:
                            exits[exit_bar_idx2] = True
                        in_position = False
                        active_chain_low = None
                    else:
                        exits[exit_bar_idx] = True
                        in_position = False
                        active_chain_low = None
                continue

        # --- deteccion de nueva cadena terminando en i ---
        if chain_end[i] and not in_position and not pending_break:
            pending_t = i
            pending_R = roof_at[i]
            pending_chain_low = chain_low_at[i]
            pending_break = False
            break_bar = None

        # si hay una senal pendiente de cadena, buscar ruptura dentro de w_wait
        if pending_t is not None and not pending_break and i > pending_t:
            if close[i] > pending_R:
                pending_break = True
                break_bar = i
            elif (i - pending_t) >= w_wait:
                # caduca
                pending_t = None
                pending_R = None
                pending_chain_low = None

        # si hubo ruptura, la entrada va en la apertura de la barra siguiente
        if pending_break and not in_position:
            entry_idx = break_bar + 1
            if entry_idx < n and entry_idx == i:
                if hour[entry_idx] < 16 or hour[entry_idx] > 22 or hour[entry_idx] == 0:
                    pass  # descartada, nunca diferida
                else:
                    entries[entry_idx] = True
                    in_position = True
                    position_entry_bar = entry_idx
                    active_chain_low = pending_chain_low
                pending_break = False
                pending_t = None
                pending_R = None
                pending_chain_low = None
            elif entry_idx < n and i > entry_idx:
                # ya pasó, limpiar por seguridad
                pending_break = False
                pending_t = None
                pending_R = None
                pending_chain_low = None

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits