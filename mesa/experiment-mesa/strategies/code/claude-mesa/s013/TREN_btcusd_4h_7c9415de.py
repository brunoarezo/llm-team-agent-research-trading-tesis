import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "s_log": (0.01, 0.06, "float"),
    "n_up": (2, 6, "int"),
    "n_dn": (2, 6, "int"),
    "w_look": (8, 32, "int"),
}


def indicators(df, s_log, n_up, n_dn, w_look):
    close = df["close"].astype(float)

    # Indice de ladrillo logaritmico (continuo -> floor para discretizar)
    log_close = np.log(close)
    b = np.floor(log_close / s_log)

    # Minimo del indice de ladrillo sobre las ultimas w_look barras YA CERRADAS
    # anteriores a t: se shiftea 1 para excluir la barra actual, luego rolling.
    b_prev = b.shift(1)
    b_low = b_prev.rolling(window=w_look, min_periods=w_look).min()

    # Distancia de la rejilla actual respecto del minimo de la ventana
    up_dist = b - b_low

    out = pd.DataFrame(index=df.index)
    out["log_close"] = log_close
    out["brick_index"] = b
    out["brick_low_window"] = b_low
    out["up_distance"] = up_dist

    return out


def generate_signals(df, s_log, n_up, n_dn, w_look):
    HOLD_MAX = 60  # presupuesto de ciclo fijo, NO optimizable (10 dias en 4h)

    ind = indicators(df, s_log=s_log, n_up=n_up, n_dn=n_dn, w_look=w_look)
    b = ind["brick_index"]
    up_dist = ind["up_distance"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Hora de broker: se intenta usar el indice si trae informacion horaria;
    # si no esta disponible, se asume que todas las barras son operables.
    try:
        hours = df.index.hour
        has_hour_info = True
    except AttributeError:
        hours = None
        has_hour_info = False

    up_dist_vals = up_dist.values
    b_vals = b.values

    in_position = False
    entry_idx = -1
    b_max = -np.inf
    pending_entry = False  # senal de entrada valida pero diferida por hora 00:00

    for i in range(n):
        up_ok = not np.isnan(up_dist_vals[i])
        is_midnight = False
        if has_hour_info:
            is_midnight = (hours[i] == 0)

        if not in_position:
            raw_signal = up_ok and (up_dist_vals[i] >= n_up)

            if pending_entry:
                # Diferido desde una barra de 00:00 anterior: entrar ahora
                # si la condicion sigue cumpliendose y esta barra es operable.
                if raw_signal and not is_midnight:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    b_max = b_vals[i]
                    pending_entry = False
                elif raw_signal and is_midnight:
                    pending_entry = True
                else:
                    pending_entry = False
            elif raw_signal:
                if is_midnight:
                    pending_entry = True
                else:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    b_max = b_vals[i]
        else:
            # Actualizar maximo de ladrillo desde la entrada
            if not np.isnan(b_vals[i]) and b_vals[i] > b_max:
                b_max = b_vals[i]

            bars_held = i - entry_idx
            trailing_hit = (not np.isnan(b_vals[i])) and (b_vals[i] <= b_max - n_dn)
            time_hit = bars_held >= HOLD_MAX

            exit_signal = trailing_hit or time_hit

            if exit_signal:
                if is_midnight:
                    # Diferir cierre a la proxima barra (04:00), se sigue
                    # evaluando/actualizando b_max mientras tanto.
                    pass
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    b_max = -np.inf

    return entries, exits