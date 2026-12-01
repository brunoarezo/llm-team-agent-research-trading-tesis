import pandas as pd
import numpy as np

# NOTA: se asume que el índice temporal de df ya está expresado en la hora
# local del mercado de referencia (hora en la que cotiza el contado del NDX).
# No se importa nada de zonas horarias porque solo se permite pandas/numpy/math.

PARAM_SPACE = {
    "pre_close": (1, 6, "int"),    # barras antes del cierre de contado (razonable ~2)
    "post_open": (1, 6, "int"),    # barras después de la apertura de contado (razonable ~1)
    "hold_max": (10, 40, "int"),   # tope de barras en cartera si la hora de salida no aparece (razonable ~24)
}


def _entry_exit_hours(pre_close, post_open):
    # Hora de cierre de contado ~16:00, hora de apertura de contado ~9:00
    # (aproximación entera del horario de sesión, ya que trabajamos en barras de 1h).
    entry_hour = (16 - int(pre_close)) % 24
    exit_hour = (9 + int(post_open)) % 24
    return entry_hour, exit_hour


def indicators(df, pre_close, post_open, hold_max):
    entry_hour, exit_hour = _entry_exit_hours(pre_close, post_open)

    hour = df.index.hour
    dow = df.index.dayofweek
    is_weekday = dow < 5

    # Distancias horarias puramente calendáricas respecto al bar actual,
    # sin usar ningún dato de precio futuro: solo dependen del timestamp propio de la barra.
    hours_to_close = (16 - hour) % 24
    hours_since_open = (hour - 9) % 24

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour.astype(float)
    out["dayofweek"] = dow.astype(float)
    out["is_weekday"] = is_weekday.astype(float)
    out["hours_to_close"] = hours_to_close.astype(float)
    out["hours_since_open"] = hours_since_open.astype(float)
    out["entry_hour"] = float(entry_hour)
    out["exit_hour"] = float(exit_hour)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, pre_close, post_open, hold_max):
    n = len(df)
    entry_hour, exit_hour = _entry_exit_hours(pre_close, post_open)
    hold_max = int(hold_max)

    hours = df.index.hour.values
    weekday = df.index.dayofweek.values
    dates = df.index.date  # array de fechas de calendario, solo del propio timestamp

    is_entry_hour = (hours == entry_hour) & (weekday < 5)
    is_exit_hour = (hours == exit_hour) & (weekday < 5)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_pos = -1
    entry_date = None

    for i in range(n):
        if not in_position:
            if is_entry_hour[i]:
                entries[i] = True
                in_position = True
                entry_pos = i
                entry_date = dates[i]
        else:
            bars_held = i - entry_pos
            # Salida natural: primera barra de un día de calendario posterior
            # al de la entrada que cae en la hora de reapertura buscada.
            reached_exit_hour = is_exit_hour[i] and (dates[i] > entry_date)
            # Salida forzada: si esa hora no aparece en los datos (festivo,
            # sesión reducida, hueco en el histórico) antes de hold_max barras.
            forced = bars_held >= hold_max
            if reached_exit_hour or forced:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits