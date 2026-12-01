import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sesion_n": (10, 60, "int"),
    "rango_mult": (0.6, 1.4, "float"),
    "centro_frac": (0.15, 0.5, "float"),
    "ny_close_hour": (17, 22, "int"),
    "eu_fix_hour": (7, 11, "int"),
}


def _session_bounds(df, ny_close_hour, eu_fix_hour):
    """Para cada barra, calcula flags de inicio/fin de la sesión NY del día
    natural, y la hora de fijación europea del día natural siguiente."""
    hours = df.index.hour
    is_ny_close_bar = (hours == (ny_close_hour % 24))
    is_eu_fix_bar = (hours == (eu_fix_hour % 24))
    return is_ny_close_bar, is_eu_fix_bar


def indicators(df, sesion_n, rango_mult, centro_frac, ny_close_hour, eu_fix_hour):
    idx = df.index
    day = pd.Series(idx.date, index=idx)

    is_ny_close_bar, is_eu_fix_bar = _session_bounds(df, ny_close_hour, eu_fix_hour)

    # Aproximamos la "sesión americana" del día natural como las barras desde
    # las 00:00 hasta la barra de cierre de NY (inclusive), usando el día
    # calendario de la propia barra. Con datos horarios continuos esto capta
    # el tramo intradía relevante sin mirar al futuro: cada barra solo agrega
    # información hasta sí misma.
    grp = day.groupby(day)

    # Máximo y mínimo acumulados dentro del día natural (solo pasado del día)
    day_high = df["high"].groupby(day).cummax()
    day_low = df["low"].groupby(day).cummin()

    # Valor materializado del rango de sesión en la barra de cierre de NY:
    # ese es el rango "final" de la sesión americana de ese día.
    session_range_raw = day_high - day_low
    session_range_at_close = session_range_raw.where(is_ny_close_bar)
    # Propagamos hacia adelante el último rango de sesión NY cerrado conocido,
    # sin usar datos futuros (ffill solo mira hacia atrás).
    last_closed_session_range = session_range_at_close.ffill()

    # Cierre y "centro" de la sesión materializados en la barra de cierre NY
    close_at_ny = df["close"].where(is_ny_close_bar)
    high_at_ny = day_high.where(is_ny_close_bar)
    low_at_ny = day_low.where(is_ny_close_bar)
    mid_at_ny = ((high_at_ny + low_at_ny) / 2.0)
    offset_at_ny = (close_at_ny - mid_at_ny).abs()
    offset_frac_at_ny = offset_at_ny / high_at_ny.sub(low_at_ny).replace(0, np.nan)

    last_offset_frac = offset_frac_at_ny.ffill()
    last_session_low = low_at_ny.ffill()
    last_session_high = high_at_ny.ffill()

    # Media móvil del rango de sesión sobre las últimas sesion_n sesiones
    # cerradas, calculada solo con valores ya conocidos en cada barra
    # (shift(1) para excluir el rango de la sesión que se acaba de cerrar
    # de estar contaminando su propia referencia futura no aplica aquí
    # porque last_closed_session_range ya es información pasada; usamos
    # una media sobre la serie de rangos ya materializados hasta la fecha).
    session_range_series = session_range_at_close.dropna()
    avg_range_series = session_range_series.rolling(sesion_n, min_periods=max(3, sesion_n // 3)).mean()
    avg_range_series = avg_range_series.reindex(df.index).ffill()

    weekday = pd.Series(idx.dayofweek, index=idx)  # 0=lunes ... 4=viernes

    out = pd.DataFrame(index=idx)
    out["is_ny_close_bar"] = is_ny_close_bar
    out["is_eu_fix_bar"] = is_eu_fix_bar
    out["weekday"] = weekday
    out["last_closed_session_range"] = last_closed_session_range
    out["avg_session_range"] = avg_range_series
    out["range_ratio"] = last_closed_session_range / avg_range_series.replace(0, np.nan)
    out["last_offset_frac"] = last_offset_frac
    out["last_session_low"] = last_session_low
    out["last_session_high"] = last_session_high
    out["absorption_regime"] = (out["range_ratio"] < rango_mult) & (out["last_offset_frac"] < centro_frac)
    return out


def generate_signals(df, sesion_n, rango_mult, centro_frac, ny_close_hour, eu_fix_hour):
    ind = indicators(df, sesion_n, rango_mult, centro_frac, ny_close_hour, eu_fix_hour)

    not_friday = ind["weekday"] != 4
    regime_ok = ind["absorption_regime"].fillna(False)

    entries = (
        ind["is_ny_close_bar"]
        & not_friday
        & regime_ok
        & ind["range_ratio"].notna()
        & ind["last_offset_frac"].notna()
    )
    entries = entries.fillna(False)

    # Salida: siguiente barra de fijación europea (hold fijo de una noche).
    # Marcamos como salida programada la primera barra eu_fix posterior a
    # cada entrada. Como no podemos mirar al futuro para "saber" que hubo
    # una entrada previa sin usar información futura sobre la propia
    # señal de entrada (la entrada de la barra actual sí es conocida en
    # el momento en que ocurre), propagamos con ffill un contador de
    # entrada activa y cerramos en la siguiente barra eu_fix, lo cual es
    # válido porque solo usa el pasado (la propia entrada) y el presente
    # (si esta barra es la fijación europea).
    entry_pending = entries.astype(int)
    # posición "abierta desde" -> propagar hacia adelante el índice de la
    # última entrada (ffill de la propia serie de entradas, información
    # estrictamente pasada/presente)
    last_entry_flag = entries.where(entries).ffill().fillna(False).astype(bool)

    # Salida por fijación europea: solo dispara si hay una entrada activa
    # pendiente de cerrar (evita cerrar en fixings sin posición).
    exit_by_fix = ind["is_eu_fix_bar"] & last_entry_flag

    # Salida por invalidación estructural: precio cae por debajo del mínimo
    # de la sesión americana previa que motivó la entrada. Usamos el
    # last_session_low vigente en cada barra (ya materializado, sin mirar
    # al futuro) y el close actual de la barra.
    invalidation = last_entry_flag & (df["close"] < ind["last_session_low"])

    exits_raw = (exit_by_fix | invalidation).fillna(False)

    # Para evitar múltiples disparos de salida consecutivos por la misma
    # entrada (una vez cerrada la posición, no debe volver a marcarse
    # salida hasta la siguiente entrada), quedamos con la primera salida
    # tras cada entrada usando un contador de estado simple basado solo
    # en el pasado.
    entries_arr = entries.to_numpy()
    exits_raw_arr = exits_raw.to_numpy()
    exits_final = np.zeros(len(df), dtype=bool)
    in_position = False
    for i in range(len(df)):
        if not in_position and entries_arr[i]:
            in_position = True
            continue
        if in_position and exits_raw_arr[i]:
            exits_final[i] = True
            in_position = False

    exits = pd.Series(exits_final, index=df.index)

    return entries, exits