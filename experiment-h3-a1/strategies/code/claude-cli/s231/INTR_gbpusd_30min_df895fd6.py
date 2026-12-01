import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_prev": (2, 10, "int"),
    "hora_entrada": (0.5, 3.0, "float"),
    "hora_fixing": (14.0, 18.0, "float"),
    "hold_max": (2, 12, "int"),
    "dias_activos_mask": (1, 31, "int"),
}


def _weekday_allowed(idx, dias_activos_mask):
    # dias_activos_mask es un entero de 5 bits: bit0=lunes ... bit4=viernes
    wd = idx.weekday
    allowed = np.zeros(len(idx), dtype=bool)
    for b in range(5):
        if (dias_activos_mask >> b) & 1:
            allowed |= (wd == b)
    return allowed


def _bars_per_day(df, hora_fixing):
    # Fracción de hora del día (0-24) para cada barra
    return df.index.hour + df.index.minute / 60.0


def indicators(df, n_prev, hora_entrada, hora_fixing, hold_max, dias_activos_mask):
    idx = df.index
    hour_frac = _bars_per_day(df, hora_fixing)

    hora_gatillo = hora_fixing - hora_entrada

    # día calendario para agrupar por jornada
    day_key = idx.normalize()

    close = df["close"]

    # retorno acumulado de las n_prev barras cerradas previas a la barra actual,
    # calculado solo con datos pasados (sin usar barras del día siguiente:
    # se resetea el cálculo agrupando por día)
    ret_1bar = close.pct_change()

    # suma acumulada de retornos de las últimas n_prev barras (rolling normal, no centrado)
    roll_ret = ret_1bar.rolling(window=n_prev, min_periods=n_prev).sum()

    # invalidar el valor si la ventana de n_prev barras cruza la medianoche
    # (mezcla datos del día anterior): comprobamos que las n_prev barras
    # pertenezcan al mismo day_key
    day_key_series = pd.Series(day_key, index=idx)
    same_day = day_key_series == day_key_series.shift(n_prev - 1)
    roll_ret = roll_ret.where(same_day)

    out = pd.DataFrame(index=idx)
    out["hour_frac"] = hour_frac
    out["hora_gatillo"] = hora_gatillo
    out["roll_ret_prev"] = roll_ret
    out["day_key"] = day_key
    out["weekday_ok"] = _weekday_allowed(idx, dias_activos_mask)
    return out


def generate_signals(df, n_prev, hora_entrada, hora_fixing, hold_max, dias_activos_mask):
    ind = indicators(df, n_prev, hora_entrada, hora_fixing, hold_max, dias_activos_mask)
    idx = df.index
    n = len(idx)

    hour_frac = ind["hour_frac"].values
    hora_gatillo = hora_entrada and (hora_fixing - hora_entrada)
    roll_ret = ind["roll_ret_prev"].values
    weekday_ok = ind["weekday_ok"].values
    day_key = ind["day_key"].values

    # Identificar la barra de entrada: primera barra del día cuya hora >=
    # hora_gatillo (hora de fixing - hora_entrada), sobre la barra recien cerrada.
    # Usamos comparación con tolerancia de media barra para robustez frente a
    # timeframe fijo, y exigimos que sea la PRIMERA barra del día que cumple
    # esa condición para no re-entrar varias veces el mismo día.
    entry_hour_target = hora_fixing - hora_entrada

    is_entry_hour = hour_frac >= entry_hour_target
    # primera vez que se cumple is_entry_hour dentro del mismo día
    first_flag = np.zeros(n, dtype=bool)
    prev_day = None
    day_hit = False
    for i in range(n):
        d = day_key[i]
        if d != prev_day:
            day_hit = False
            prev_day = d
        if is_entry_hour[i] and not day_hit:
            first_flag[i] = True
            day_hit = True

    ret_negative = roll_ret < 0.0

    entries_arr = first_flag & ret_negative & weekday_ok & ~np.isnan(roll_ret)

    # Salida: primera barra del día cuya hora >= hora_fixing (contiene o sigue
    # inmediatamente a la fijación), marcada de forma similar (primera ocurrencia).
    is_exit_hour = hour_frac >= hora_fixing
    exit_first_flag = np.zeros(n, dtype=bool)
    prev_day = None
    day_hit = False
    for i in range(n):
        d = day_key[i]
        if d != prev_day:
            day_hit = False
            prev_day = d
        if is_exit_hour[i] and not day_hit:
            exit_first_flag[i] = True
            day_hit = True

    exits_arr = np.zeros(n, dtype=bool)

    # Recorremos las entradas para fijar la salida programada o forzosa tras
    # hold_max barras, lo que ocurra primero, sin solapar posiciones.
    in_position = False
    entry_idx = -1
    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            scheduled_exit = exit_first_flag[i]
            forced_exit = bars_held >= hold_max
            if scheduled_exit or forced_exit:
                exits_arr[i] = True
                in_position = False
            # evitar nuevas entradas mientras se está en posición
            entries_arr[i] = False

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)
    return entries, exits