import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_days": (1, 5, "int"),
    "depth_atr": (0.05, 0.6, "float"),
    "target_atr": (0.4, 1.6, "float"),
    "hold_max": (6, 32, "int"),
}


def _session_hour(index):
    # Hora de la jornada de broker (0,2,4,...,22) extraída del timestamp.
    return index.hour


def indicators(df, n_days, depth_atr, target_atr, hold_max):
    bars_per_day = 12  # barras de 2h en una jornada de broker (00:00 a 22:00)
    window = int(bars_per_day * n_days)

    low = df["low"]
    high = df["high"]
    bar_range = high - low

    # La jornada en curso empieza en la barra de 00:00. Para que level/scale
    # de una jornada no incluyan ninguna barra de esa misma jornada, agrupamos
    # por bloques de 12 barras (día de broker) y usamos el día COMPLETO previo.
    hour = _session_hour(df.index)
    # id de jornada: se incrementa cada vez que empieza un bloque de 00:00.
    # Usamos un contador acumulado basado en la posición, asumiendo barras
    # regulares de 2h; si hay huecos, igual se mantiene el conteo por barra.
    n = len(df)
    bar_pos = np.arange(n)
    day_id = bar_pos // bars_per_day  # 12 barras por jornada, en orden temporal

    day_id_s = pd.Series(day_id, index=df.index)

    # low mínimo y rango medio por jornada completa
    daily_min_low = low.groupby(day_id_s).min()
    daily_mean_range = bar_range.groupby(day_id_s).mean()

    # Para cada barra, necesitamos la agregación de las n_days jornadas
    # completas anteriores a la jornada actual. Construimos series indexadas
    # por day_id con rolling sobre n_days jornadas, shift(1) para excluir la
    # jornada en curso.
    unique_days = daily_min_low.index
    roll_min_low = daily_min_low.rolling(window=n_days, min_periods=n_days).min()
    roll_mean_range = daily_mean_range.rolling(window=n_days, min_periods=n_days).mean()

    # shift(1): la jornada actual no participa, solo las n_days anteriores completas
    level_by_day = roll_min_low.shift(1)
    scale_by_day = roll_mean_range.shift(1)

    level = day_id_s.map(level_by_day)
    scale = day_id_s.map(scale_by_day)
    level.index = df.index
    scale.index = df.index

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["scale"] = scale
    out["hour"] = hour
    out["low"] = low
    out["close"] = df["close"]
    out["threshold"] = level - depth_atr * scale
    return out


def generate_signals(df, n_days, depth_atr, target_atr, hold_max):
    ind = indicators(df, n_days, depth_atr, target_atr, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    level = ind["level"].to_numpy()
    scale = ind["scale"].to_numpy()
    hour = ind["hour"].to_numpy()
    low = ind["low"].to_numpy()
    close = df["close"].to_numpy()
    threshold = ind["threshold"].to_numpy()

    allowed_hours = {16, 18, 20}  # reloj fijado: sin la barra de 22:00
    stop_mult = 1.5  # constante clavada, no optimizable

    valid_scale = ~np.isnan(scale) & (scale > 0)
    valid_level = ~np.isnan(level)
    hour_ok = np.isin(hour, list(allowed_hours))

    signal = valid_scale & valid_level & hour_ok & (low <= threshold)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    u = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            target_hit = close[t] >= entry_price + target_atr * u
            time_up = bars_held >= hold_max
            stop_hit = close[t] <= entry_price - stop_mult * u

            if target_hit or time_up or stop_hit:
                exit_hour = hour[t]
                if exit_hour == 0:
                    # Trasladar liquidación a la barra de 02:00 (la siguiente).
                    if t + 1 < n:
                        exits_arr[t + 1] = True
                    else:
                        exits_arr[t] = True
                else:
                    exits_arr[t] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                u = np.nan
                continue

        if not in_position and signal[t]:
            entries_arr[t] = True
            in_position = True
            entry_idx = t
            entry_price = close[t]
            u = scale[t]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits