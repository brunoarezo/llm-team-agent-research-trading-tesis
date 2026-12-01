import numpy as np
import pandas as pd

# Barras de composicion de la caja: CONSTANTE de diseno (ver razonamiento:
# n_comp y n_look median lo mismo y eran colineales, se fija n_comp y se deja
# libre solo n_look).
N_COMP = 8
# Guarda de altura economica de la caja: R minimo = 0.15% del precio.
MIN_BOX_PCT = 0.0015
# Fraccion de R usada para el stop, congelada en la entrada.
STOP_FRAC = 0.5

PARAM_SPACE = {
    "n_look": (8, 30, "int"),
    "entry_window": (4, 18, "int"),
    "tgt_box": (1.0, 5.0, "float"),
    "hold_max": (8, 32, "int"),
}


def indicators(df, n_look, entry_window, tgt_box, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Caja de N_COMP barras cerradas (incluye la barra actual, nada futuro).
    box_hi = high.rolling(N_COMP).max()
    box_lo = low.rolling(N_COMP).min()
    rng = box_hi - box_lo

    # Minimo ordinal de rng en las ultimas n_look barras (incluye la actual).
    rng_min = rng.rolling(n_look).min()

    # Guarda de altura economica: R >= 0.15% del close.
    height_guard = (rng >= MIN_BOX_PCT * close).astype(float)

    # Marca de caja: el rango actual ES el minimo ordinal de la ventana,
    # y cumple la guarda de altura.
    is_box_bool = (rng <= rng_min) & height_guard.astype(bool)
    is_box = is_box_bool.fillna(False).astype(float)

    out = pd.DataFrame(
        {
            "rng": rng,
            "box_hi": box_hi,
            "box_lo": box_lo,
            "rng_min": rng_min,
            "height_guard": height_guard,
            "is_box": is_box,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_look, entry_window, tgt_box, hold_max):
    ind = indicators(df, n_look, entry_window, tgt_box, hold_max)

    close = df["close"].to_numpy(dtype=float)
    is_box_arr = ind["is_box"].to_numpy(dtype=float)
    box_hi_arr = ind["box_hi"].to_numpy(dtype=float)
    box_lo_arr = ind["box_lo"].to_numpy(dtype=float)
    rng_arr = ind["rng"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Deteccion de la barra de las 00:00 del broker (requiere index con hora).
    try:
        hours = df.index.hour
        is_midnight = np.asarray(hours == 0)
    except AttributeError:
        is_midnight = np.zeros(n, dtype=bool)

    STATUS_IDLE = 0
    STATUS_PENDING = 1
    STATUS_IN_POS = 2

    status = STATUS_IDLE

    # Variables de la caja pendiente
    box_hi_val = 0.0
    box_lo_val = 0.0
    box_R = 0.0
    window_end = -1

    # Variables de la posicion abierta
    stop_lvl = 0.0
    target_lvl = 0.0
    entry_bar = -1
    pending_exit = False

    for i in range(n):
        if not np.isfinite(box_hi_arr[i]) or not np.isfinite(box_lo_arr[i]):
            continue

        if status == STATUS_IN_POS:
            if pending_exit:
                exits[i] = True
                status = STATUS_IDLE
                pending_exit = False
                continue

            bars_held = i - entry_bar
            stop_hit = close[i] <= stop_lvl
            target_hit = close[i] >= target_lvl
            hold_hit = bars_held >= hold_max

            if stop_hit or target_hit or hold_hit:
                if is_midnight[i]:
                    pending_exit = True
                else:
                    exits[i] = True
                    status = STATUS_IDLE
            continue

        if status == STATUS_PENDING:
            if i > window_end:
                status = STATUS_IDLE
                continue

            if close[i] < box_lo_val:
                status = STATUS_IDLE
                continue

            if close[i] > box_hi_val:
                if not is_midnight[i]:
                    entries[i] = True
                    entry_price = close[i]
                    stop_lvl = box_hi_val - STOP_FRAC * box_R
                    target_lvl = entry_price + tgt_box * box_R
                    entry_bar = i
                    status = STATUS_IN_POS
                # si es barra de 00:00, se salta la entrada y se sigue
                # contrastando en barras siguientes mientras no expire.
            continue

        # status == STATUS_IDLE: solo aqui se pueden marcar cajas nuevas.
        if is_box_arr[i] >= 0.5:
            box_hi_val = box_hi_arr[i]
            box_lo_val = box_lo_arr[i]
            box_R = rng_arr[i]
            window_end = i + entry_window
            status = STATUS_PENDING

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s