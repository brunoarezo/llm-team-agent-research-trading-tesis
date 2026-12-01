import pandas as pd
import numpy as np

# Constantes fijas de la sesión de contado de Tokio (NO son parámetros libres:
# definen la estructura horaria de la sesión, no se optimizan).
TOKYO_OPEN_HOUR = 9          # apertura de la sesión de contado (hora local del índice)
TOKYO_CLOSE_HOUR = 15        # cierre de la sesión de contado
ENTRY_HOUR = TOKYO_OPEN_HOUR + 2   # "segunda barra tras la apertura" -> 11:00

PARAM_SPACE = {
    "r_threshold": (0.05, 3.0, "float"),  # magnitud mínima (en %) del retorno negativo de la sesión previa
    "dow_min": (0, 4, "int"),             # límite inferior del rango de días de semana (0=lunes ... 4=viernes)
    "dow_max": (0, 4, "int"),             # límite superior del rango de días de semana
    "hold_bars": (1, 4, "int"),           # nº máximo de barras en la posición antes del cierre forzado
}


def _session_indicators(df):
    """Calcula, sin usar información futura, el día de la semana, la hora
    local y el retorno de la sesión de contado de Tokio INMEDIATAMENTE
    ANTERIOR (ya cerrada) mapeado a cada barra del día siguiente."""
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)
    day_key = pd.Series(idx.normalize(), index=idx)

    is_session = (hour >= TOKYO_OPEN_HOUR) & (hour < TOKYO_CLOSE_HOUR)

    # Precio de apertura/cierre de la sesión de contado, solo en barras de sesión
    session_open_px = df["open"].where(is_session)
    session_close_px = df["close"].where(is_session)

    # Agregados por día calendario (un valor por día, usando solo datos de ESE día)
    open_per_day = session_open_px.groupby(day_key).first()
    close_per_day = session_close_px.groupby(day_key).last()

    session_return_by_day = close_per_day / open_per_day - 1.0

    # Se desplaza una posición en el eje de DÍAS (no de barras): el retorno
    # de la sesión de contado del día d solo queda disponible para el día d+1,
    # que arranca varias horas después de que la sesión d ya haya cerrado.
    prev_session_return_by_day = session_return_by_day.shift(1)

    prev_session_return = day_key.map(prev_session_return_by_day)

    return hour, dow, prev_session_return


def indicators(df, r_threshold, dow_min, dow_max, hold_bars):
    hour, dow, prev_session_return = _session_indicators(df)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour.astype(float)
    out["dow"] = dow.astype(float)
    out["prev_session_return_pct"] = prev_session_return * 100.0
    return out


def generate_signals(df, r_threshold, dow_min, dow_max, hold_bars):
    ind = indicators(df, r_threshold, dow_min, dow_max, hold_bars)
    hour = ind["hour"]
    dow = ind["dow"]
    prev_ret_pct = ind["prev_session_return_pct"]

    lo = min(dow_min, dow_max)
    hi = max(dow_min, dow_max)

    threshold_pct = -abs(r_threshold)

    entries = (
        (hour == ENTRY_HOUR)
        & (dow >= lo)
        & (dow <= hi)
        & (prev_ret_pct < threshold_pct)
    )
    entries = entries.fillna(False).astype(bool)

    # Salida 1: cierre de la sesión de contado (última barra de la sesión)
    exit_session_close = (hour == TOKYO_CLOSE_HOUR - 1).fillna(False).to_numpy()

    # Salida 2: transcurridas hold_bars barras desde la entrada
    n = len(df)
    entries_arr = entries.to_numpy()
    exit_hold = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries_arr)
    hb = int(hold_bars)
    target_positions = entry_positions + hb
    valid = target_positions < n
    exit_hold[target_positions[valid]] = True

    exits_arr = exit_session_close | exit_hold
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits