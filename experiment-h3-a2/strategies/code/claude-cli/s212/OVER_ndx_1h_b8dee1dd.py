import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (14, 17, "int"),
    "range_pct": (0.2, 0.6, "float"),
    "range_lookback": (10, 60, "int"),
    "hold_bars": (1, 4, "int"),
}


def _session_range(df, close_hour):
    """Calcula, para cada barra, el rango (high-low) de la sesion de contado
    a la que pertenece esa barra, usando solo informacion ya conocida hasta
    esa barra (sin mirar el futuro)."""
    hours = df.index.hour
    dates = df.index.normalize()

    session_high = pd.Series(np.where(hours <= close_hour, df["high"].values, np.nan), index=df.index)
    session_low = pd.Series(np.where(hours <= close_hour, df["low"].values, np.nan), index=df.index)

    # Maximo y minimo acumulados dentro del dia (solo pasado/presente de la sesion)
    session_high = session_high.groupby(dates).cummax()
    session_low = session_low.groupby(dates).cummin()

    return session_high, session_low


def indicators(df, close_hour, range_pct, range_lookback, hold_bars):
    hours = df.index.hour
    dates = df.index.normalize()

    session_high, session_low = _session_range(df, close_hour)
    day_range = session_high - session_low

    # Marca la ultima barra de la sesion de contado americana (hora == close_hour)
    is_close_bar = (hours == close_hour)

    # Rango final de la jornada, tomado solo en la barra de cierre y propagado
    # hacia adelante (ffill) para poder compararlo en la barra en la que se decide entrar.
    closed_day_range = day_range.where(is_close_bar)
    closed_day_range_ffill = closed_day_range.ffill()

    # Umbral: percentil range_pct de las ultimas range_lookback jornadas cerradas,
    # calculado unicamente con valores de cierres de sesion pasados (shift(1) evita
    # incluir el propio dia en su percentil de referencia).
    daily_closed_range = closed_day_range.dropna()
    threshold_daily = daily_closed_range.shift(1).rolling(
        window=range_lookback, min_periods=max(5, range_lookback // 3)
    ).quantile(range_pct)
    # Reindexar el umbral diario (calculado en barras de cierre) a todo el index intradia
    threshold = threshold_daily.reindex(df.index).ffill()

    # Barras desde la reapertura del contado americano (hora 0 tras el cierre = primera barra del dia siguiente)
    is_open_bar = (hours == ((close_hour + 1) % 24)) if False else None  # placeholder no usado

    out = pd.DataFrame(index=df.index)
    out["day_range"] = day_range
    out["closed_day_range"] = closed_day_range_ffill
    out["range_threshold"] = threshold
    out["is_close_bar"] = is_close_bar.astype(float)
    return out


def generate_signals(df, close_hour, range_pct, range_lookback, hold_bars):
    hours = df.index.index if False else df.index.hour
    dates = df.index.normalize()

    ind = indicators(df, close_hour, range_pct, range_lookback, hold_bars)
    is_close_bar = ind["is_close_bar"] == 1.0

    # Condicion de entrada: en la barra de cierre de sesion, el rango de la jornada
    # que acaba de terminar esta por debajo de su percentil historico (sesion tranquila).
    entry_condition = is_close_bar & (ind["day_range"] < ind["range_threshold"])

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_bar_positions = np.flatnonzero(is_close_bar.to_numpy())

    # hora de reapertura: primera hora de sesion del dia siguiente = 0 (o la que sea
    # segun los datos); identificamos la reapertura como la barra siguiente a un
    # "hueco" de dia dentro de las horas de sesion, es decir la primera barra cuyo
    # dia calendario es distinto del de la barra de cierre inmediatamente anterior.
    day_codes = dates.values

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for pos in close_bar_positions:
        if not entry_condition.iloc[pos]:
            continue
        entries_arr[pos] = True

        # Buscar la barra de reapertura: la primera barra tras 'pos' cuyo dia
        # calendario sea distinto (nuevo dia de sesion).
        close_day = day_codes[pos]
        reopen_idx = None
        for j in range(pos + 1, n):
            if day_codes[j] != close_day:
                reopen_idx = j
                break
        if reopen_idx is None:
            # No hay reapertura futura en los datos: forzar salida en la ultima barra disponible
            entries_arr[pos] = entries_arr[pos]  # se mantiene la entrada
            exits_arr[n - 1] = True
            continue

        exit_idx = reopen_idx + (hold_bars - 1)
        if exit_idx >= n:
            exit_idx = n - 1
        exits_arr[exit_idx] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits