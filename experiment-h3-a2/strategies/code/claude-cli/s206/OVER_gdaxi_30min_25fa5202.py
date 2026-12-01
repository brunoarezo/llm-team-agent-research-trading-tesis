import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pct_alto": (0.5, 0.95, "float"),
    "ret_max": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}

# Horas fijas de la sesión de contado (Xetra, CET aprox. 09:00-17:30),
# constantes de mercado, NO parámetros libres. Se asume timestamp de barra
# = inicio del intervalo de 30min, por lo que la última barra de la sesión
# empieza a las 17:00 y la primera a las 09:00.
_SESSION_START_MIN = 9 * 60
_SESSION_LAST_BAR_MIN = 17 * 60


def _core(df, pct_alto, ret_max, atr_n, stop_atr):
    idx = df.index
    minute_of_day = idx.hour * 60 + idx.minute

    in_session = (minute_of_day >= _SESSION_START_MIN) & (minute_of_day <= _SESSION_LAST_BAR_MIN)
    is_first_bar = minute_of_day == _SESSION_START_MIN
    is_last_bar = minute_of_day == _SESSION_LAST_BAR_MIN

    date_key = pd.Series(idx.date, index=idx)

    high_masked = df["high"].where(in_session)
    low_masked = df["low"].where(in_session)
    close_masked = df["close"].where(in_session)

    # Rango de la sesión: acumulado dentro del propio dia, usando solo
    # barras ya cerradas de esa misma sesion (causal por construccion).
    session_high = high_masked.groupby(date_key).cummax()
    session_low = low_masked.groupby(date_key).cummin()
    session_range = session_high - session_low

    # Cierre de la primera barra de cada sesion, propagado hacia adelante
    # dentro del mismo dia (solo usa informacion pasada dentro del dia).
    first_close = close_masked.where(is_first_bar).groupby(date_key).ffill()

    pct_pos = (close_masked - session_low) / session_range.replace(0.0, np.nan)
    session_move = (close_masked - first_close).abs()

    # Barras diarias construidas SOLO con barras de la sesion de contado,
    # una fila por fecha de calendario.
    daily_high = high_masked.groupby(date_key).max()
    daily_low = low_masked.groupby(date_key).min()
    daily_close = close_masked.groupby(date_key).last()
    prev_daily_close = daily_close.shift(1)  # dia anterior, no futuro

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_daily_close).abs(),
            (daily_low - prev_daily_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    # Correccion clave anti-lookahead: se desplaza un dia MAS de lo que
    # ya implica el rolling, de forma que el ATR asignado al dia D se
    # calcula unicamente con sesiones estrictamente ANTERIORES a D. Esto
    # permite volcarlo sobre cualquier barra intradia del dia D (incluidas
    # las anteriores a la barra de cierre) sin usar informacion del propio
    # dia D todavia no cerrada.
    atr_daily_prior = atr_daily.shift(1)
    atr_intraday = date_key.map(atr_daily_prior)

    session_move_atr = session_move / atr_intraday.replace(0.0, np.nan)

    raw_entry = (
        is_last_bar
        & pct_pos.notna() & (pct_pos < pct_alto)
        & session_move_atr.notna() & (session_move_atr < ret_max)
        & session_range.notna() & (session_range > 0.0)
    )
    entries = raw_entry.fillna(False).astype(bool)

    # Precio y ATR de la ultima entrada, propagados hacia adelante (pasado).
    entry_price = df["close"].where(entries).ffill()
    entry_atr = atr_intraday.where(entries).ffill()

    # Estado "en posicion": se activa en la barra de entrada y se
    # desactiva en la siguiente apertura de sesion (salida fija por hold).
    # Construido solo con ffill (informacion pasada), sin shift negativo.
    state_raw = pd.Series(np.nan, index=idx)
    state_raw[entries] = 1.0
    state_raw[is_first_bar] = 0.0
    in_position = state_raw.ffill().fillna(0.0).astype(bool)

    entry_price_valid = entry_price.where(in_position)
    entry_atr_valid = entry_atr.where(in_position)
    stop_level = entry_price_valid - stop_atr * entry_atr_valid

    stop_hit = (
        (~in_session)
        & stop_level.notna()
        & df["low"].notna()
        & (df["low"] <= stop_level)
    )

    exits = (is_first_bar | stop_hit).fillna(False).astype(bool)

    out = pd.DataFrame(index=idx)
    out["in_session"] = in_session.astype(float)
    out["session_high"] = session_high
    out["session_low"] = session_low
    out["pct_pos"] = pct_pos
    out["session_move_atr"] = session_move_atr
    out["atr_daily_prior"] = atr_intraday
    out["entry_price"] = entry_price_valid
    out["stop_level"] = stop_level

    return out, entries, exits


def indicators(df, pct_alto, ret_max, atr_n, stop_atr):
    out, _, _ = _core(df, pct_alto, ret_max, atr_n, stop_atr)
    return out


def generate_signals(df, pct_alto, ret_max, atr_n, stop_atr):
    _, entries, exits = _core(df, pct_alto, ret_max, atr_n, stop_atr)
    return entries, exits