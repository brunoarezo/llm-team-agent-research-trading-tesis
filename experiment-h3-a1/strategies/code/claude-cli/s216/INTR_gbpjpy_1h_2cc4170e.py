import pandas as pd
import numpy as np
import math

# Ventanas de sesión fijas por calendario (horas asumidas en UTC).
# Sesión asiática (Tokio): 00:00-08:00 UTC.
# Sesión de Londres: 08:00-17:00 UTC (apertura a las 08:00, última barra a las 16:00).
ASIAN_START_HOUR = 0
ASIAN_END_HOUR = 8
LONDON_OPEN_HOUR = 8
LONDON_END_HOUR = 17

PARAM_SPACE = {
    "comp_mult": (0.2, 3.0, "float"),
    "vent_n": (1, 10, "int"),
    "stop_atr": (0.2, 3.0, "float"),
    "hold_max": (2, 20, "int"),
    "atr_period": (5, 30, "int"),
}


def _session_frame(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hour = df.index.hour
    day_key = pd.Series(df.index.normalize(), index=df.index)

    is_asian = pd.Series((hour >= ASIAN_START_HOUR) & (hour < ASIAN_END_HOUR), index=df.index)
    is_london = pd.Series((hour >= LONDON_OPEN_HOUR) & (hour < LONDON_END_HOUR), index=df.index)
    is_london_last = pd.Series(hour == (LONDON_END_HOUR - 1), index=df.index)

    london_position = is_london.astype(int).groupby(day_key).cumsum()

    # True Range / ATR causales (solo usan la barra actual y anteriores).
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Máximo/mínimo asiático como máximo/mínimo acumulado DENTRO de la sesión
    # asiática (cummax/cummin, sin mirar barras futuras), luego propagado hacia
    # adelante (ffill) durante el resto del día para que las barras de Londres
    # dispongan del rango ya cerrado.
    high_masked = high.where(is_asian)
    low_masked = low.where(is_asian)
    asian_high = high_masked.groupby(day_key).cummax().groupby(day_key).ffill()
    asian_low = low_masked.groupby(day_key).cummin().groupby(day_key).ffill()

    # ATR vigente al cierre asiático: último valor de ATR observado durante la
    # sesión asiática, propagado hacia adelante durante el resto del día.
    atr_masked = atr.where(is_asian)
    asian_atr = atr_masked.groupby(day_key).ffill()

    asian_range = asian_high - asian_low
    compression_ratio = asian_range / asian_atr
    compression_ok = asian_range < asian_atr  # se multiplica por comp_mult afuera

    return {
        "day_key": day_key,
        "hour": pd.Series(hour, index=df.index),
        "is_asian": is_asian,
        "is_london": is_london,
        "is_london_last": is_london_last,
        "london_position": london_position,
        "atr": atr,
        "asian_high": asian_high,
        "asian_low": asian_low,
        "asian_range": asian_range,
        "asian_atr": asian_atr,
        "compression_ratio": compression_ratio,
    }


def indicators(df, comp_mult, vent_n, stop_atr, hold_max, atr_period):
    s = _session_frame(df, atr_period)

    stop_level = s["asian_high"] - stop_atr * s["asian_atr"]
    compression_ok = (s["asian_range"] < comp_mult * s["asian_atr"]).astype(float)
    entry_window_ok = (s["is_london"] & (s["london_position"] <= vent_n)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["hour"] = s["hour"]
    out["is_asian"] = s["is_asian"].astype(float)
    out["is_london"] = s["is_london"].astype(float)
    out["is_london_last"] = s["is_london_last"].astype(float)
    out["london_position"] = s["london_position"].astype(float)
    out["atr"] = s["atr"]
    out["asian_high"] = s["asian_high"]
    out["asian_low"] = s["asian_low"]
    out["asian_range"] = s["asian_range"]
    out["asian_atr"] = s["asian_atr"]
    out["compression_ratio"] = s["compression_ratio"]
    out["stop_level"] = stop_level
    out["compression_ok"] = compression_ok
    out["entry_window_ok"] = entry_window_ok
    return out


def generate_signals(df, comp_mult, vent_n, stop_atr, hold_max, atr_period):
    s = _session_frame(df, atr_period)
    close = df["close"]

    asian_high = s["asian_high"]
    stop_level = asian_high - stop_atr * s["asian_atr"]
    compression_ok = (s["asian_range"] < comp_mult * s["asian_atr"])
    is_london = s["is_london"]
    is_london_last = s["is_london_last"]
    london_position = s["london_position"]
    day_key = s["day_key"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_v = close.values
    asian_high_v = asian_high.values
    stop_level_v = stop_level.values
    compression_ok_v = compression_ok.values
    is_london_v = is_london.values
    is_london_last_v = is_london_last.values
    london_position_v = london_position.values
    day_v = day_key.values

    in_position = False
    entry_bar = -1
    entered_today = False
    current_day = None

    for i in range(n):
        d = day_v[i]

        if d != current_day:
            # Cambio de día: si por algún hueco de datos quedó una posición
            # abierta sin haber tocado la última barra de Londres, se fuerza
            # el cierre retroactivo en la última barra ya procesada (pasado).
            if in_position and i > 0:
                exits[i - 1] = True
                in_position = False
                entry_bar = -1
            current_day = d
            entered_today = False

        if in_position:
            bars_held = i - entry_bar
            stop_hit = close_v[i] < stop_level_v[i]
            time_exit = bars_held >= hold_max
            forced_close = bool(is_london_last_v[i])
            if stop_hit or time_exit or forced_close:
                exits[i] = True
                in_position = False
                entry_bar = -1

        if (not in_position) and (not entered_today):
            if (
                bool(is_london_v[i])
                and london_position_v[i] <= vent_n
                and bool(compression_ok_v[i])
                and not math.isnan(asian_high_v[i])
                and close_v[i] > asian_high_v[i]
            ):
                entries[i] = True
                in_position = True
                entry_bar = i
                entered_today = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits