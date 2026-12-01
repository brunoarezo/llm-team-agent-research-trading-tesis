import pandas as pd
import numpy as np

PARAM_SPACE = {
    "kmax": (0.8, 2.5, "float"),
    "qtop": (0.30, 0.85, "float"),
    "n_atr": (10, 90, "int"),
    "hold": (1, 2, "int"),
}


def _session_day_positions(df):
    """
    Devuelve, para cada barra:
      - day_code: codigo entero de la fecha (sesion) a la que pertenece
      - pos_in_day: posicion (0-based) de la barra dentro de su fecha
      - is_last_of_day: True si es la ultima barra observada de esa fecha
      - last_idx_of_day: posicion entera (iloc) de la ultima barra de esa fecha,
        para poder localizar el cierre de sesion sin aritmetica de fechas/horas.
    Todo se calcula por POSICION, nunca por hora de reloj, usando numpy puro
    para evitar cualquier operacion de pandas que dependa de una freq del
    DatetimeIndex (shift con freq, asfreq, resample, etc.).
    """
    idx = df.index
    dates = idx.normalize() if hasattr(idx, "normalize") else pd.to_datetime(idx).normalize()
    date_vals = dates.values
    n = len(df)

    day_code = np.zeros(n, dtype=np.int64)
    pos_in_day = np.zeros(n, dtype=np.int64)
    last_idx_of_day = np.zeros(n, dtype=np.int64)

    code = -1
    prev_date = None
    start_i = 0
    for i in range(n):
        d = date_vals[i]
        if prev_date is None or d != prev_date:
            code += 1
            start_i = i
            prev_date = d
        day_code[i] = code
        pos_in_day[i] = i - start_i

    # ultima posicion observada de cada fecha (recorrido hacia atras)
    last_i_for_code = {}
    for i in range(n - 1, -1, -1):
        c = day_code[i]
        if c not in last_i_for_code:
            last_i_for_code[c] = i
    for i in range(n):
        last_idx_of_day[i] = last_i_for_code[day_code[i]]

    is_last_of_day = (np.arange(n) == last_idx_of_day)

    return day_code, pos_in_day, is_last_of_day, last_idx_of_day


def indicators(df, kmax, qtop, n_atr, hold):
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    tr = high - low

    atr = np.full(n, np.nan, dtype=float)
    n_atr = int(n_atr)
    # ATR_i = media de TR sobre las n_atr barras ANTERIORES a i (sin incluir i).
    # Se calcula con una suma acumulada desplazada manualmente (sin .shift con freq).
    csum = np.cumsum(tr)
    for i in range(n):
        if i >= n_atr:
            total = csum[i - 1] - (csum[i - 1 - n_atr] if (i - 1 - n_atr) >= 0 else 0.0)
            atr[i] = total / n_atr

    rng = high - low
    valid_range = rng > 0
    pos = np.where(valid_range, (close - low) / np.where(valid_range, rng, np.nan), np.nan)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "pos_in_range": pos,
            "range_ratio": np.where(atr > 0, tr / atr, np.nan),
        },
        index=df.index,
    )
    return out


def generate_signals(df, kmax, qtop, n_atr, hold):
    n = len(df)
    ind = indicators(df, kmax, qtop, n_atr, hold)

    tr = ind["tr"].to_numpy(dtype=float)
    atr = ind["atr"].to_numpy(dtype=float)
    pos = ind["pos_in_range"].to_numpy(dtype=float)

    open_ = df["open"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    hold = int(hold)

    day_code, pos_in_day, is_last_of_day, last_idx_of_day = _session_day_positions(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid_bar = high > low

    raw_signal = np.zeros(n, dtype=bool)
    has_atr = ~np.isnan(atr) & (atr > 0)
    has_pos = ~np.isnan(pos)
    cond = has_atr & has_pos & valid_bar & (tr >= kmax * atr) & (pos >= qtop)
    # descartar senal si la barra i es la ultima de su fecha
    cond = cond & (~is_last_of_day)
    raw_signal[:] = cond

    in_position = False
    exit_pos = -1  # iloc de la barra en que se debe salir

    for i in range(n):
        if in_position:
            if i == exit_pos:
                exits[i] = True
                in_position = False
            continue

        if i == 0:
            continue

        # La senal se generó en la barra anterior (i-1); entrada al open de i,
        # solo si i pertenece a la misma fecha que i-1.
        j = i - 1
        if raw_signal[j] and day_code[i] == day_code[j]:
            entries[i] = True
            in_position = True
            last_i = last_idx_of_day[i]
            target_hold_exit = i + hold
            exit_pos = min(target_hold_exit, last_i)
            # si la propia barra de entrada ya fuera la ultima del dia
            # (no deberia pasar por construccion, pero por seguridad):
            if exit_pos <= i:
                exit_pos = min(i + 1, last_i)
                if exit_pos <= i:
                    # no hay barra de salida disponible dentro de la sesion
                    in_position = False
                    entries[i] = False

    # seguridad: si queda posicion abierta al final de la serie sin salida marcada
    if in_position and exit_pos >= 0 and exit_pos < n and not exits[exit_pos]:
        exits[exit_pos] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits