import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (6.0, 11.0, "float"),        # hora de apertura europea (hora local del dato)
    "ventana_horas": (0.5, 4.0, "float"),    # ventana tras la apertura en la que se permite entrar
    "hora_fin": (14.0, 22.0, "float"),       # hora de cierre de la sesión europea (fin de la operativa)
    "k_break": (0.0, 1.0, "float"),          # múltiplo de la amplitud nocturna para confirmar ruptura
    "k_stop": (0.0, 1.0, "float"),           # múltiplo de la amplitud nocturna para invalidar la ruptura
}


def _session_fields(df, hora_ini, ventana_horas, hora_fin):
    """
    Calcula, usando UNICAMENTE la marca de tiempo propia de cada barra
    (nunca el valor de otras filas), a qué sesión europea pertenece cada
    barra y si es una barra de "noche" (fuera de sesión) o de "día"
    (dentro de sesión).

    session_date agrupa correctamente:
      - las barras de la tarde/noche de un día (posteriores a hora_fin) con
        la sesión europea del día SIGUIENTE (porque temporalmente ocurren
        antes de esa apertura), evitando así mezclar el cierre nocturno de
        HOY con el propio rango nocturno de HOY (que sería mirar al futuro).
      - las barras de madrugada de un día (anteriores a hora_ini) con la
        sesión europea de ESE MISMO día.
    """
    idx = df.index
    hour_frac = pd.Series(
        idx.hour + idx.minute / 60.0 + idx.second / 3600.0, index=df.index
    )
    date_norm = pd.Series(idx.normalize(), index=df.index)

    # si la barra cae en/tras el cierre de sesión, pertenece a la noche
    # que precede a la apertura del día SIGUIENTE
    session_date = date_norm.where(hour_frac < hora_fin, date_norm + pd.Timedelta(days=1))

    is_night = (hour_frac < hora_ini) | (hour_frac >= hora_fin)
    is_day = (hour_frac >= hora_ini) & (hour_frac < hora_fin)
    in_window = is_day & (hour_frac < (hora_ini + ventana_horas))

    return hour_frac, session_date, is_night, is_day, in_window


def indicators(df, hora_ini, ventana_horas, hora_fin, k_break, k_stop):
    hour_frac, session_date, is_night, is_day, in_window = _session_fields(
        df, hora_ini, ventana_horas, hora_fin
    )

    # valores nocturnos SOLO de barras de noche; para las demás filas queda NaN
    high_night = df["high"].where(is_night)
    low_night = df["low"].where(is_night)

    # máximo/mínimo nocturno ACUMULADO dentro de cada sesión: en cada barra
    # de noche usa solo esa barra y las anteriores de la misma noche (causal)
    night_high_running = high_night.groupby(session_date).cummax()
    night_low_running = low_night.groupby(session_date).cummin()

    # se propaga hacia adelante (ffill) DENTRO de cada sesión: cuando llegan
    # las barras de día, el valor ya quedó fijado por las barras de noche
    # anteriores (que son estrictamente pasadas), sin usar ninguna barra
    # posterior a la actual
    night_high = night_high_running.groupby(session_date).ffill()
    night_low = night_low_running.groupby(session_date).ffill()

    night_range = night_high - night_low
    breakout_level = night_high + k_break * night_range
    stop_level = night_high - k_stop * night_range

    out = pd.DataFrame(index=df.index)
    out["hour_frac"] = hour_frac
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["night_range"] = night_range
    out["breakout_level"] = breakout_level
    out["stop_level"] = stop_level
    return out


def generate_signals(df, hora_ini, ventana_horas, hora_fin, k_break, k_stop):
    hour_frac, session_date, is_night, is_day, in_window = _session_fields(
        df, hora_ini, ventana_horas, hora_fin
    )
    ind = indicators(df, hora_ini, ventana_horas, hora_fin, k_break, k_stop)
    breakout_level = ind["breakout_level"]
    stop_level = ind["stop_level"]

    # entrada larga: primera barra dentro de la ventana horaria cuyo cierre
    # supera el nivel de ruptura (todo basado en datos ya conocidos)
    raw_entry = in_window & breakout_level.notna() & (df["close"] > breakout_level)

    # un solo intento por día: solo sobrevive la primera ocurrencia por sesión
    entry_rank = raw_entry.groupby(session_date).cumsum()
    entries = raw_entry & (entry_rank == 1)

    # salida programada: la última barra de 30min antes del cierre de sesión.
    # Se identifica solo por la hora propia de la barra (timeframe fijo de
    # 30min), sin mirar si existen barras posteriores en el dataset.
    bar_hours = 0.5
    last_day_bar = is_day & (hour_frac >= (hora_fin - bar_hours))

    # invalidación de la ruptura: el cierre cae por debajo del nivel de stop
    stop_hit = is_day & stop_level.notna() & (df["close"] < stop_level)

    exits = last_day_bar | stop_hit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits