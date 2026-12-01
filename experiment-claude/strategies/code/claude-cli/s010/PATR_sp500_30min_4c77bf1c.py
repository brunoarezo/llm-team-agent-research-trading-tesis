import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_len": (5, 60, "int"),      # nº de sesiones previas para la mediana de actividad
    "atr_len": (5, 30, "int"),      # barras de 30min para el ATR del stop
    "stop_atr": (1.0, 6.0, "float"),  # múltiplo de ATR para el stop de protección
}

# Horarios en "minutos desde medianoche UTC" de las barras de 30min relevantes
_M_1430 = 14 * 60 + 30   # apertura de la primera barra de la sesión de contado
_M_1900 = 19 * 60        # apertura de la barra 19:00-19:30 (referencia de retorno/actividad)
_M_1930 = 19 * 60 + 30   # apertura de la barra de entrada (19:30-20:00)
_M_2030 = 20 * 60 + 30   # apertura de la última barra de la sesión (20:30-21:00)


def _session_minutes(df):
    return df.index.hour * 60 + df.index.minute


def indicators(df, act_len, atr_len, stop_atr):
    minutes = _session_minutes(df)
    session_date = pd.Series(df.index.normalize(), index=df.index)

    # Barras válidas de la sesión de contado americana (14:30 a 21:00 UTC)
    in_session = (minutes >= _M_1430) & (minutes <= _M_2030)

    # --- Open de la primera barra de la sesión, propagado hacia adelante ---
    # ffill dentro de cada sesión: solo usa el propio valor pasado (14:30), nunca futuro.
    open_1430 = df["open"].where(minutes == _M_1430)
    session_open = open_1430.groupby(session_date).ffill()
    session_open = session_open.where(in_session)

    # --- Close de la barra 19:00-19:30, propagado hacia adelante desde esa barra ---
    close_1900_raw = df["close"].where(minutes == _M_1900)
    close_1900 = close_1900_raw.groupby(session_date).ffill()
    close_1900 = close_1900.where(in_session)

    session_return_1900 = close_1900 - session_open

    # --- Actividad (volumen, proxy de tics) acumulada de la sesión hasta cada barra ---
    # cumsum es causal: en la barra t solo suma volumen de t y de barras previas.
    vol_in_session = df["volume"].where(in_session, 0.0)
    cum_activity_session = vol_in_session.groupby(session_date).cumsum()

    # Actividad acumulada justo hasta la barra 19:00-19:30 (punto de decisión), propagada
    act_1900_raw = cum_activity_session.where(minutes == _M_1900)
    cum_activity_1900 = act_1900_raw.groupby(session_date).ffill()
    cum_activity_1900 = cum_activity_1900.where(in_session)

    # --- Umbral de actividad: mediana de las act_len sesiones ANTERIORES (sin la actual) ---
    # Se agrega primero un valor por sesión (día) y se aplica shift(1) a nivel diario ANTES
    # de mapear de vuelta a las barras intradía: así el umbral del día d solo puede depender
    # de días estrictamente anteriores a d, nunca de barras futuras dentro del propio día d.
    daily_activity_1900 = cum_activity_1900.groupby(session_date).max()
    daily_activity_threshold = (
        daily_activity_1900.rolling(act_len, min_periods=act_len).median().shift(1)
    )
    activity_threshold = session_date.map(daily_activity_threshold)

    # --- ATR de atr_len barras, usado únicamente con el valor conocido al cierre de la
    # barra ANTERIOR a la barra de entrada (shift(1)), nunca con el rango de la propia barra ---
    prev_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_len, min_periods=atr_len).mean()
    atr_known_at_open = atr.shift(1)

    # --- Nivel de stop fijado en la barra de entrada (19:30) con datos ya conocidos ---
    is_entry_bar_time = minutes == _M_1930
    stop_level_raw = (df["open"] - stop_atr * atr_known_at_open).where(is_entry_bar_time)
    stop_level = stop_level_raw.groupby(session_date).ffill()
    stop_level = stop_level.where(in_session)

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["close_1900"] = close_1900
    out["session_return_1900"] = session_return_1900
    out["cum_activity_1900"] = cum_activity_1900
    out["activity_threshold"] = activity_threshold
    out["atr_known_at_open"] = atr_known_at_open
    out["stop_level"] = stop_level
    return out


def generate_signals(df, act_len, atr_len, stop_atr):
    ind = indicators(df, act_len, atr_len, stop_atr)
    minutes = _session_minutes(df)

    is_entry_bar_time = minutes == _M_1930
    is_final_bar_time = minutes == _M_2030
    is_after_entry_time = minutes > _M_1930

    direction_ok = ind["session_return_1900"] > 0
    activity_ok = ind["cum_activity_1900"] > ind["activity_threshold"]

    entries = is_entry_bar_time & direction_ok.fillna(False) & activity_ok.fillna(False)

    exit_at_close = is_final_bar_time
    stop_hit = is_after_entry_time & ind["stop_level"].notna() & (df["close"] < ind["stop_level"])
    exits = exit_at_close | stop_hit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits