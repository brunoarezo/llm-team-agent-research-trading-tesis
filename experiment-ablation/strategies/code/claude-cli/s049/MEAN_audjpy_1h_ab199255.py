import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_sigma": (0.5, 3.0, "float"),
    "ma_period": (10, 50, "int"),
    "lookback_sessions": (10, 40, "int"),
    "recovery_frac": (0.2, 0.8, "float"),
    "stop_mult": (0.5, 3.0, "float"),
}


def _session_id(index):
    # Sesión asiática: horas 00:00-06:59 (server time) del día -> agrupa por fecha
    # Cada sesión "asiática" identificada por la fecha del día que corresponde.
    return index.normalize()


def _asian_session_return(df):
    # Rendimiento acumulado desde la primera barra tras el cierre de NY (00:00)
    # hasta la barra actual, calculado dentro de cada sesión (día) de forma
    # causal (expanding dentro del día).
    day = df.index.normalize()
    close = df["close"]
    # primer close del día (referencia de apertura de sesión asiática)
    first_close_of_day = close.groupby(day).transform("first")
    # log-return acumulado desde el inicio del día hasta la barra actual
    session_ret = np.log(close / first_close_of_day)
    return session_ret, day


def indicators(df, k_sigma, ma_period, lookback_sessions, recovery_frac, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    session_ret, day = _asian_session_return(df)

    hour = df.index.hour
    is_european_open = (hour >= 7) & (hour <= 9)

    # Rendimiento de sesión asiática "final" del día: el último valor de
    # session_ret observado durante horas asiáticas (00:00-06:59), propagado
    # de forma causal (ffill) hacia las barras posteriores del mismo día.
    is_asian_hours = (hour >= 0) & (hour <= 6)
    asian_ret_masked = session_ret.where(is_asian_hours)
    # forward-fill dentro de cada día: usa solo información pasada
    asian_session_return = asian_ret_masked.groupby(day).ffill()

    # Rango asiático (high-low) durante horas asiáticas, propagado causalmente
    high_masked = high.where(is_asian_hours)
    low_masked = low.where(is_asian_hours)
    asian_high = high_masked.groupby(day).cummax()
    asian_low = low_masked.groupby(day).cummin()
    asian_high = asian_high.groupby(day).ffill()
    asian_low = asian_low.groupby(day).ffill()
    asian_range = asian_high - asian_low

    # Serie diaria del rendimiento asiático final (un valor por día), tomado
    # como el último valor observado en horas asiáticas de cada día, sin usar
    # información del futuro: se calcula por día y se desplaza (shift(1) por
    # día) para las estadísticas de sesiones pasadas.
    daily_asian_ret = asian_ret_masked.groupby(day).last()
    daily_asian_ret = daily_asian_ret.ffill()  # por si un día no tuvo barras asiáticas aún

    # Desviación típica móvil de los rendimientos de sesión asiática de las
    # últimas `lookback_sessions` sesiones PREVIAS (excluye el día actual).
    daily_std = daily_asian_ret.rolling(lookback_sessions, min_periods=5).std()
    daily_std_prev = daily_std.shift(1)  # solo sesiones pasadas, no la de hoy

    # Mapear el std diario (calculado con días previos) a cada barra intradía
    # vía el índice de día -> se hace un reindex causal usando merge_asof-like
    # con groupby.first sobre el día actual.
    std_map = daily_std_prev.reindex(day.values)
    std_map.index = df.index
    asian_std = std_map

    ma_close = close.rolling(ma_period, min_periods=1).mean()

    out = pd.DataFrame(index=df.index)
    out["asian_session_return"] = asian_session_return
    out["asian_std"] = asian_std
    out["asian_range"] = asian_range
    out["asian_low_level"] = asian_low
    out["ma_close"] = ma_close
    out["is_european_open"] = is_european_open.astype(float)
    out["threshold"] = -k_sigma * asian_std
    return out


def generate_signals(df, k_sigma, ma_period, lookback_sessions, recovery_frac, stop_mult):
    ind = indicators(df, k_sigma, ma_period, lookback_sessions, recovery_frac, stop_mult)
    close = df["close"]
    hour = df.index.hour
    day = df.index.normalize()

    is_european_open = (hour >= 7) & (hour <= 9)

    below_threshold = ind["asian_session_return"] < ind["threshold"]
    below_ma = close < ind["ma_close"]
    valid_std = ind["asian_std"].notna() & (ind["asian_std"] > 0)

    entries = is_european_open & below_threshold & below_ma & valid_std
    entries = entries.fillna(False)

    # --- Salidas ---
    # 1) Salida por tiempo: al llegar a la barra de apertura americana
    #    (hora 13-15) del mismo día en que se entró, máximo 8 barras después.
    #    Se implementa como: hora de la barra dentro de la ventana americana
    #    Y han transcurrido barras desde la entrada dentro del mismo día.
    is_us_open = (hour >= 13) & (hour <= 15)

    # 2) Salida por recuperación: el precio recupera una fracción
    #    (recovery_frac) del desvío asiático medido, respecto al nivel mínimo
    #    asiático de ese día (proxy causal del "desvío en la entrada").
    recovery_level = ind["asian_low_level"] + recovery_frac * ind["asian_range"]
    recovered = close > recovery_level

    # 3) Stop: precio cae adicionalmente stop_mult veces el rango asiático
    #    por debajo del mínimo asiático del día.
    stop_level = ind["asian_low_level"] - stop_mult * ind["asian_range"]
    stopped = close < stop_level

    time_exit = is_us_open & (~is_european_open)

    exits = (time_exit | recovered | stopped).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits