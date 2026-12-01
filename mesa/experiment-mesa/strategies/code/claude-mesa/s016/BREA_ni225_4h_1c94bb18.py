import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "buf": (0.1, 1.2, "float"),
    "na": (10, 80, "int"),
    "hold": (6, 48, "int"),
}

BROKER_HOURS = {0, 4, 8, 12, 16, 20}


def _broker_day(idx):
    # Día de broker: cambia en la hora 0 del timestamp.
    h = idx.hour
    d = idx.normalize()
    # si la hora es menor que 0 (nunca), no aplica; el día de broker es la fecha
    # normalizada (00:00 de ese mismo día calendario) porque las barras usan
    # horas ancla [0,4,8,12,16,20] dentro del mismo día calendario.
    return d


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def _compute_level_and_atr(df, na):
    idx = df.index
    hour = idx.hour
    bday = _broker_day(idx)

    tr = _true_range(df)
    # ATR sobre barras de 4h anteriores a la actual (dato cerrado): excluye la barra actual.
    atr = tr.shift(1).rolling(window=na, min_periods=na).mean()

    # Nivel(d) = max(high) de las barras de hora 12,16,20 del día de broker d-1,
    # asignado a todas las barras del día d (00:00,04:00,08:00... en adelante).
    is_night = hour.isin([12, 16, 20])
    night_high = df["high"].where(is_night)

    tmp = pd.DataFrame({"bday": bday, "night_high": night_high}, index=idx)
    # Máximo del high nocturno por día de broker.
    day_level = tmp.groupby("bday")["night_high"].max()

    # Para asignar Nivel(d) a cada barra del día d, necesitamos el nivel del día ANTERIOR
    # (d-1) por cada día calendario de broker d. Como bday son fechas normalizadas
    # consecutivas en días calendario, desplazamos la serie de niveles por día.
    unique_days = day_level.index.sort_values()
    day_level_shifted = day_level.reindex(unique_days)
    # nivel asignado al día d = nivel calculado en el día d-1
    level_prev = day_level_shifted.shift(1)
    level_prev.index = unique_days

    nivel = bday.map(level_prev)
    nivel = pd.Series(nivel.values, index=idx)

    return nivel, atr


def indicators(df, buf, na, hold):
    idx = df.index
    hour = idx.hour

    nivel, atr = _compute_level_and_atr(df, na)

    umbral = nivel + buf * atr
    is_candidate = pd.Series(hour, index=idx).isin([4, 8])
    is_midnight = pd.Series(hour, index=idx).isin([0])

    out = pd.DataFrame(index=idx)
    out["nivel"] = nivel
    out["atr"] = atr
    out["umbral"] = umbral
    out["is_candidate"] = is_candidate.astype(float)
    out["is_midnight"] = is_midnight.astype(float)
    out["dist_to_umbral"] = df["close"] - umbral
    out["dist_to_nivel"] = df["close"] - nivel
    return out


def generate_signals(df, buf, na, hold):
    idx = df.index
    n = len(idx)
    hour = pd.Series(idx.hour, index=idx)
    bday = _broker_day(idx)

    nivel, atr = _compute_level_and_atr(df, na)
    umbral = nivel + buf * atr

    close = df["close"]
    is_candidate = hour.isin([4, 8])
    is_operable = hour != 0  # barras no-medianoche, donde se evalúan salidas y se permiten cierres

    valid = nivel.notna() & atr.notna() & close.notna()
    breakout = valid & is_candidate & (close > umbral)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    entry_nivel = np.nan

    bday_vals = bday.values
    close_vals = close.values
    breakout_vals = breakout.values
    operable_vals = is_operable.values
    nivel_vals = nivel.values

    # Para evitar más de una entrada por día de broker, rastreamos el último día en que ya se entró
    last_entry_day = None

    i = 0
    while i < n:
        if not in_position:
            if breakout_vals[i]:
                day_i = bday_vals[i]
                if last_entry_day is None or day_i != last_entry_day:
                    entries[i] = True
                    in_position = True
                    entry_i = i
                    entry_nivel = nivel_vals[i]
                    last_entry_day = day_i
        else:
            # Evaluar salidas solo en barras operables (hora != 0)
            if operable_vals[i]:
                bars_held = i - entry_i
                clock_exit = bars_held >= hold
                invalidation_exit = (not np.isnan(entry_nivel)) and (close_vals[i] < entry_nivel)
                if clock_exit or invalidation_exit:
                    exits[i] = True
                    in_position = False
                    entry_i = -1
                    entry_nivel = np.nan
        i += 1

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits