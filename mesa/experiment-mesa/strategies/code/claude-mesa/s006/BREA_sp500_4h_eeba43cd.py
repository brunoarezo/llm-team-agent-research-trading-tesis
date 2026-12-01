import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_break": (5, 20, "int"),
    "w_comp": (10, 52, "int"),
    "w_exit": (12, 46, "int"),
    "hold_max": (44, 165, "int"),
}


def indicators(df, w_break, w_comp, w_exit, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # R_rec: rango de las w_comp barras que terminan en t-1 (sin incluir la actual)
    high_prev = high.shift(1)
    low_prev = low.shift(1)
    r_rec = high_prev.rolling(window=w_comp).max() - low_prev.rolling(window=w_comp).min()

    # R_ant: rango de las w_comp barras inmediatamente anteriores a la ventana de R_rec
    high_prev_shifted = high_prev.shift(w_comp)
    low_prev_shifted = low_prev.shift(w_comp)
    r_ant = high_prev_shifted.rolling(window=w_comp).max() - low_prev_shifted.rolling(window=w_comp).min()

    # C_max: maximo de los close de las ultimas w_break barras, incluida la actual
    c_max = close.rolling(window=w_break).max()

    # Minimo de los w_exit cierres ANTERIORES a la barra actual (sin incluirla)
    exit_min_prev = close.shift(1).rolling(window=w_exit).min()

    out = pd.DataFrame(index=df.index)
    out["r_rec"] = r_rec
    out["r_ant"] = r_ant
    out["c_max"] = c_max
    out["close"] = close
    out["exit_min_prev"] = exit_min_prev
    out["compression"] = (r_rec < r_ant).astype(float)
    out["breakout"] = (close >= c_max).astype(float)

    return out


def generate_signals(df, w_break, w_comp, w_exit, hold_max):
    ind = indicators(df, w_break, w_comp, w_exit, hold_max)

    close = df["close"]
    idx = df.index

    min_hist = 2 * w_comp + w_break
    bar_count = np.arange(len(df))
    enough_history = bar_count >= min_hist

    # Hora del broker: 00:00 no operable para entradas, y salidas se retrasan si caen a las 00:00
    try:
        hour = idx.hour
        is_midnight = pd.Series(hour == 0, index=idx)
    except AttributeError:
        is_midnight = pd.Series(False, index=idx)

    compression_ok = ind["r_rec"] < ind["r_ant"]
    breakout_ok = close >= ind["c_max"]

    raw_entry_signal = (
        compression_ok
        & breakout_ok
        & pd.Series(enough_history, index=idx)
        & ind["r_rec"].notna()
        & ind["r_ant"].notna()
        & ind["c_max"].notna()
    )

    # No se abre en barra de medianoche; la señal no se arrastra (no se recicla en la barra siguiente)
    entry_candidate = raw_entry_signal & (~is_midnight)

    exit_min_prev = ind["exit_min_prev"]
    ordinal_exit_cond = close < exit_min_prev
    ordinal_exit_cond = ordinal_exit_cond & exit_min_prev.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_candidate_arr = entry_candidate.to_numpy()
    ordinal_exit_arr = ordinal_exit_cond.to_numpy()
    is_midnight_arr = is_midnight.to_numpy()

    in_position = False
    entry_bar_idx = -1
    pending_exit = False  # salida pendiente por caer en barra de 00:00

    for i in range(n):
        if not in_position:
            if entry_candidate_arr[i]:
                entries[i] = True
                in_position = True
                entry_bar_idx = i
                pending_exit = False
            continue

        # en posicion: evaluar salida solo desde la barra SIGUIENTE a la entrada
        if i <= entry_bar_idx:
            continue

        bars_held = i - entry_bar_idx

        should_exit = False

        if pending_exit:
            should_exit = True
        else:
            exit_by_ordinal = bool(ordinal_exit_arr[i])
            exit_by_hold = bars_held >= hold_max
            if exit_by_ordinal or exit_by_hold:
                should_exit = True

        if should_exit:
            if is_midnight_arr[i]:
                # se retrasa el cierre a la barra siguiente (04:00)
                pending_exit = True
            else:
                exits[i] = True
                in_position = False
                entry_bar_idx = -1
                pending_exit = False

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)

    return entries, exits