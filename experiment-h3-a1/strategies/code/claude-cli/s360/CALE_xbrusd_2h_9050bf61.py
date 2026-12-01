import numpy as np
import pandas as pd

PARAM_SPACE = {
    "day_entry": (0, 4, "int"),      # 0=lunes ... 4=viernes (día UTC de la semana para la entrada)
    "hour_entry": (0, 11, "int"),    # índice de tramo de 2h -> hora real = (hour_entry % 12) * 2
    "ret_floor": (0.01, 0.15, "float"),  # piso de caída semanal tolerado (no comprar en cascada)
    "hold_bars": (3, 40, "int"),     # barras de 2h que se mantiene la posición
    "k": (3, 30, "int"),             # nº de barras previas a la entrada usadas para el máximo barrera
}


def _prev_week_return(df):
    """Retorno de la semana calendario previa YA CERRADA, sin usar datos futuros.

    Para cada barra se asigna el período semanal (lunes-domingo) al que pertenece.
    El retorno de la semana anterior (ya completa) se calcula una sola vez por
    semana y se "pega" a todas las barras de la semana siguiente, momento en el
    que ese dato ya es información pasada conocida.
    """
    close = df["close"]
    period = df.index.to_period("W")  # semanas lunes-domingo

    weekly_close_by_period = close.groupby(period).last()
    weekly_return_by_period = weekly_close_by_period.pct_change()
    # el retorno de la semana P-1 se asigna a todas las barras de la semana P
    prev_week_return_by_period = weekly_return_by_period.shift(1)

    period_series = pd.Series(period, index=df.index)
    prev_week_ret = period_series.map(prev_week_return_by_period)
    prev_week_ret.index = df.index
    return prev_week_ret.astype(float)


def indicators(df, day_entry, hour_entry, ret_floor, hold_bars, k):
    k = int(k)

    prev_week_ret = _prev_week_return(df)

    # Nivel barrera: máximo de las k barras PREVIAS a la actual (excluye la actual)
    roll_high_k = df["high"].rolling(window=k, min_periods=k).max().shift(1)

    out = pd.DataFrame(
        {
            "prev_week_ret": prev_week_ret,
            "roll_high_k": roll_high_k,
        },
        index=df.index,
    )
    return out


def generate_signals(df, day_entry, hour_entry, ret_floor, hold_bars, k):
    day_entry = int(day_entry)
    hour_entry = int(hour_entry)
    hold_bars = int(hold_bars)
    k = int(k)

    ind = indicators(df, day_entry, hour_entry, ret_floor, hold_bars, k)
    prev_week_ret = ind["prev_week_ret"]

    # Alinea la hora del parámetro a los tramos reales de 2h (0,2,4,...,22)
    actual_hour = (hour_entry % 12) * 2

    weekday_match = pd.Series(df.index.dayofweek == day_entry, index=df.index)
    hour_match = pd.Series(df.index.hour == actual_hour, index=df.index)
    ret_cond = (prev_week_ret >= -ret_floor).fillna(False)

    entries = (weekday_match & hour_match & ret_cond).fillna(False)

    n = len(df)
    close_vals = df["close"].to_numpy()
    high_vals = df["high"].to_numpy()

    entries_arr = entries.to_numpy().copy()
    exits_arr = np.zeros(n, dtype=bool)

    entry_positions = np.where(entries_arr)[0]

    for i in entry_positions:
        if i < k:
            # no hay suficientes barras previas para construir la barrera: descarta la entrada
            entries_arr[i] = False
            continue

        level = high_vals[i - k:i].max()
        max_hold_end = min(i + hold_bars, n - 1)

        exit_pos = max_hold_end
        for j in range(i + 1, max_hold_end + 1):
            if close_vals[j] > level:
                exit_pos = j
                break

        exits_arr[exit_pos] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits