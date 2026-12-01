import numpy as np
import pandas as pd

# --- Estructura de la sesión de contado de EE. UU. (NDX / Nasdaq-100) ---
# Estas son constantes de mercado (hora del servidor asumida ~ hora de Nueva York),
# no parámetros libres de la estrategia: no se optimizan, solo describen el
# horario fijo de la sesión de contado (09:30-16:00). Usarlas como reloj fijo
# evita el bug del intento anterior, donde "is_session_last_bar" se derivaba
# de un groupby que necesitaba conocer TODAS las barras del día (incluidas las
# futuras) para decidir cuál era la última. Aquí "ser la última barra" se
# decide solo con la hora:minuto de la propia barra actual, sin mirar nada
# posterior.
SESSION_OPEN_HOUR, SESSION_OPEN_MIN = 9, 30
SESSION_CLOSE_HOUR, SESSION_CLOSE_MIN = 16, 0

PARAM_SPACE = {
    "entry_hour": (13, 16, "int"),   # hora del cierre de la barra de entrada (cerca del cierre de contado)
    "entry_min": (0, 45, "int"),     # minuto del cierre de la barra de entrada (se ajusta al múltiplo de 15 más cercano)
    "ret_min": (0.0, 1.5, "float"),  # retorno mínimo acumulado de sesión (en %) exigido para entrar
    "hold_bars": (1, 8, "int"),      # barras de 15min máximas a mantener la posición tras la entrada
}


def _time_of_day_minutes(index):
    """Minutos desde medianoche de cada timestamp (dato propio de la barra, no futuro)."""
    return pd.Series(index.hour * 60 + index.minute, index=index, dtype=float)


def _snap_to_quarter(minute_value):
    """Redondea un minuto libre al múltiplo de 15 más cercano dentro de [0, 45]."""
    snapped = int(round(minute_value / 15.0) * 15)
    return min(45, max(0, snapped))


def indicators(df, entry_hour, entry_min, ret_min, hold_bars):
    idx = df.index
    entry_min_eff = _snap_to_quarter(entry_min)

    # Fecha calendario de cada barra (solo depende de la propia barra).
    session_date = idx.normalize()

    # Precio de apertura de sesión: el primer valor de 'open' de cada día.
    # transform('first') es seguro porque la primera barra del día siempre
    # ocurrió ANTES (o en el mismo instante) que cualquier otra barra del
    # mismo día: nunca se usa información de una barra posterior en el tiempo.
    session_open_price = df.groupby(session_date)["open"].transform("first")

    # Retorno acumulado de la sesión hasta la barra actual (ya cerrada), en %.
    cum_return_pct = (df["close"] / session_open_price - 1.0) * 100.0

    tod_minutes = _time_of_day_minutes(idx)
    close_tod = SESSION_CLOSE_HOUR * 60 + SESSION_CLOSE_MIN
    entry_tod = entry_hour * 60 + entry_min_eff

    # Minutos que faltan hasta el cierre de sesión, calculado solo con la hora
    # de la propia barra (reloj fijo, nunca se mira si hay barras futuras).
    minutes_to_close = close_tod - tod_minutes

    out = pd.DataFrame(index=idx)
    out["session_open_price"] = session_open_price
    out["cum_return_pct"] = cum_return_pct
    out["time_of_day_minutes"] = tod_minutes
    out["minutes_to_close"] = minutes_to_close
    out["entry_time_of_day_minutes"] = float(entry_tod)
    return out


def generate_signals(df, entry_hour, entry_min, ret_min, hold_bars):
    ind = indicators(df, entry_hour, entry_min, ret_min, hold_bars)
    idx = df.index
    n = len(df)

    close_tod = SESSION_CLOSE_HOUR * 60 + SESSION_CLOSE_MIN
    entry_tod = float(ind["entry_time_of_day_minutes"].iloc[0]) if n > 0 else None

    tod_minutes = ind["time_of_day_minutes"]

    # La barra de entrada se identifica únicamente por su propia hora:minuto
    # (reloj fijo), y la última barra de sesión también: ninguna de las dos
    # requiere saber qué pasa en barras futuras.
    is_entry_bar = tod_minutes == entry_tod
    is_last_bar = tod_minutes == float(close_tod)

    entries = (is_entry_bar & (ind["cum_return_pct"] > ret_min)).fillna(False)

    # Barras transcurridas desde la última entrada, usando solo información
    # pasada/actual (forward-fill hacia adelante en el tiempo, nunca hacia atrás).
    bar_num = np.arange(n)
    entry_positions = np.where(entries.to_numpy(), bar_num, -1)
    last_entry_pos = pd.Series(entry_positions, index=idx).replace(-1, np.nan).ffill()
    bars_since_entry = pd.Series(bar_num, index=idx) - last_entry_pos

    has_open_entry = last_entry_pos.notna()
    hold_exit = has_open_entry & (bars_since_entry >= hold_bars)

    exits = (is_last_bar | hold_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits