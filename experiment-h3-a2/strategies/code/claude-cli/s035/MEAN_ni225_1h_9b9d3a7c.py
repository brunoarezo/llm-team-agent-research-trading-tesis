import pandas as pd
import numpy as np

# --- Constantes estructurales de la sesión de contado de Tokio (hora local del
# intercambio, JST). No son parametros libres: son horarios fijos del mercado,
# no valores a optimizar.
TOKYO_SESSION_START_HOUR = 9   # barra 9:00-10:00 -> primera barra de la sesion
TOKYO_SESSION_LAST_BAR_HOUR = 14  # barra 14:00-15:00 -> ultima barra antes del cierre (15:00)

PARAM_SPACE = {
    "session_window": (10, 60, "int"),   # nro. de sesiones previas para estimar la vol. intradia tipica
    "std_mult": (0.2, 1.5, "float"),     # multiplicador del umbral sobre esa desviacion tipica
    "range_fraction": (0.1, 0.5, "float"),  # fraccion del rango del dia que define "cerca del minimo"
    "atr_period": (5, 40, "int"),        # ventana del ATR para la salida de proteccion
    "atr_stop_mult": (0.5, 3.0, "float"),  # multiplo de ATR para la distancia del stop
}


def _session_building_blocks(df):
    """Construye, sin usar informacion futura, los bloques comunes de sesion:
    apertura de la sesion, maximo/minimo acumulados del dia, y marcas de
    primera/ultima barra de la sesion de contado japonesa."""
    idx = pd.DatetimeIndex(df.index)
    hour = idx.hour

    # Clave de sesion = fecha del calendario a la que pertenece cada barra.
    session_key = pd.Series(idx.normalize(), index=df.index)

    session_open = df["open"].groupby(session_key).transform("first")
    day_high_so_far = df["high"].groupby(session_key).cummax()
    day_low_so_far = df["low"].groupby(session_key).cummin()

    is_first_bar = pd.Series(hour == TOKYO_SESSION_START_HOUR, index=df.index)
    is_last_bar = pd.Series(hour == TOKYO_SESSION_LAST_BAR_HOUR, index=df.index)

    return session_open, day_high_so_far, day_low_so_far, is_first_bar, is_last_bar


def indicators(df, session_window, std_mult, range_fraction, atr_period, atr_stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    session_open, day_high_so_far, day_low_so_far, is_first_bar, is_last_bar = _session_building_blocks(df)

    # Retorno intradia = close_actual / apertura de la sesion - 1. Usa solo la
    # apertura de la PRIMERA barra del mismo dia, que siempre es anterior o
    # igual a la barra actual: no hay informacion futura involucrada.
    intraday_return = close / session_open - 1.0

    # Desviacion tipica del retorno intradia de las ultimas `session_window`
    # sesiones, medida solo en las barras de cierre de sesion, y desplazada
    # una sesion (shift causal, no shift(-n)) para no usar el propio retorno
    # de hoy al construir el umbral de hoy.
    last_bar_returns = intraday_return.where(is_last_bar).dropna()
    session_vol = last_bar_returns.rolling(session_window, min_periods=session_window).std().shift(1)
    session_vol_full = session_vol.reindex(df.index).ffill()

    # Posicion del cierre dentro del rango del dia acumulado hasta el momento
    # (cummax/cummin, no max/min de toda la serie): en la ultima barra
    # coincide con el rango completo de la sesion.
    day_range = day_high_so_far - day_low_so_far
    close_pos_in_range = close - day_low_so_far
    range_condition = close_pos_in_range <= range_fraction * day_range

    # ATR causal estandar (rolling backward, usa cierre previo via shift(1)).
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = true_range.rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["intraday_return"] = intraday_return
    out["session_open"] = session_open
    out["day_high_so_far"] = day_high_so_far
    out["day_low_so_far"] = day_low_so_far
    out["session_vol"] = session_vol_full
    out["range_condition_gap"] = range_fraction * day_range - close_pos_in_range
    out["atr"] = atr
    out["is_first_bar"] = is_first_bar.astype(int)
    out["is_last_bar"] = is_last_bar.astype(int)
    return out


def generate_signals(df, session_window, std_mult, range_fraction, atr_period, atr_stop_mult):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, session_window, std_mult, range_fraction, atr_period, atr_stop_mult)
    session_open, day_high_so_far, day_low_so_far, is_first_bar, is_last_bar = _session_building_blocks(df)

    intraday_return = ind["intraday_return"]
    session_vol_full = ind["session_vol"]
    day_range = day_high_so_far - day_low_so_far
    close_pos_in_range = close - day_low_so_far
    range_condition = close_pos_in_range <= range_fraction * day_range
    atr = ind["atr"]

    # Entrada: al cierre de la ultima barra de la sesion de contado, caida
    # marcada respecto a la apertura de la sesion (mas alla del umbral de
    # volatilidad de las ultimas `session_window` sesiones) y cierre en el
    # tercio inferior del rango del dia (venta forzada de cierre).
    entry_condition = (
        is_last_bar
        & session_vol_full.notna()
        & (intraday_return < -std_mult * session_vol_full)
        & range_condition
    )
    entries = entry_condition.fillna(False).astype(bool)

    # Precio y ATR "congelados" en la barra de entrada, propagados solo
    # dentro de la misma ventana entre-sesiones (period_id cambia justo en la
    # primera barra de cada sesion), asi que nunca se propagan hacia
    # sesiones posteriores no relacionadas.
    period_id = is_first_bar.astype(int).cumsum()
    entry_price_active = close.where(entry_condition).groupby(period_id).ffill()
    atr_active = atr.where(entry_condition).groupby(period_id).ffill()

    protective_stop_level = entry_price_active - atr_stop_mult * atr_active
    protective_stop_trigger = (
        entry_price_active.notna()
        & (low <= protective_stop_level)
        & (~entry_condition)
    )

    # Salida normal: primera barra de la siguiente sesion de contado japonesa
    # (captura del retorno overnight). Salida de proteccion: ruptura del
    # stop basado en ATR durante la sesion nocturna.
    exits = (is_first_bar | protective_stop_trigger).fillna(False).astype(bool)

    return entries, exits