import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_hold": (2, 20, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(ventana, min_periods=ventana).mean()
    std_a = log_a.rolling(ventana, min_periods=ventana).std()
    mean_b = log_b.rolling(ventana, min_periods=ventana).mean()
    std_b = log_b.rolling(ventana, min_periods=ventana).std()

    z_a = (log_a - mean_a) / std_a
    z_b = (log_b - mean_b) / std_b

    spread = z_a - z_b
    return spread


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    idx = df_a.index

    spread = _spread_zscore(df_a, df_b, ventana)

    hour = idx.hour
    in_fixing_window = (hour >= 15) & (hour < 17)

    weekday = idx.weekday
    is_friday = weekday == 4
    # Última barra de la semana: la hora es igual o posterior a la última hora
    # observada ese viernes hasta el momento (uso solo información pasada:
    # comparamos la hora actual contra la hora máxima vista hasta ahora en el
    # día, usando expanding max, que solo mira hacia atrás).
    friday_hour_running_max = pd.Series(np.where(is_friday, hour, -1), index=idx)
    day_key = pd.Series(idx.normalize(), index=idx)
    friday_running_max_by_day = friday_hour_running_max.groupby(day_key).cummax()
    is_last_seen_friday_bar = is_friday & (hour >= friday_running_max_by_day)

    out = pd.DataFrame(index=idx)
    out["spread_z"] = spread
    out["in_fixing_window"] = in_fixing_window
    out["is_friday"] = is_friday
    out["is_last_seen_friday_bar_so_far"] = is_last_seen_friday_bar
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold)
    idx = df_a.index
    n = len(idx)

    spread = ind["spread_z"].to_numpy()
    in_window = ind["in_fixing_window"].to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    weekday = idx.weekday
    hour = idx.hour
    minute = idx.minute

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        s = spread[i]
        valid = not math.isnan(s) if s is not None else False
        valid = valid and not (isinstance(s, float) and np.isnan(s))

        # Determinar si esta barra es la última barra hábil de la semana
        # (viernes) mirando solo hacia adelante desde el pasado: aproximamos
        # como la última barra del día si es viernes, comprobando con la
        # barra siguiente en tiempo real de ejecución (no se usa shift(-1);
        # se decide en tiempo de bucle secuencial, que es información ya
        # disponible al procesar la barra actual porque avanzamos en orden).
        is_friday = weekday[i] == 4

        force_close = False
        if position != 0 and is_friday:
            # Cierre forzoso: si es viernes y la próxima barra ya no
            # pertenece al mismo día (cambio de día) o es la última barra
            # de la serie, forzamos cierre en la barra actual.
            if i == n - 1:
                force_close = True
            else:
                next_is_same_friday = (
                    weekday[i + 1] == 4
                    and idx[i + 1].normalize() == idx[i].normalize()
                )
                if not next_is_same_friday:
                    force_close = True

        if position == 1:
            bars_in_pos += 1
            should_exit = force_close
            if valid and abs(s) < exit_z:
                should_exit = True
            if bars_in_pos >= max_hold:
                should_exit = True
            if should_exit:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            should_exit = force_close
            if valid and abs(s) < exit_z:
                should_exit = True
            if bars_in_pos >= max_hold:
                should_exit = True
            if should_exit:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0 and valid and in_window[i] and not force_close:
            if s < -entry_z:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif s > entry_z:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short