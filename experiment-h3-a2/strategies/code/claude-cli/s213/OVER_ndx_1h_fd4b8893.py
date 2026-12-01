import pandas as pd
import numpy as np

# Horas fijas de la sesión de contado americana (NASDAQ), no son parámetros
# libres: la barra que arranca a las 15:00 es la última barra horaria de la
# sesión de contado (cierra a las 16:00) y la que arranca a las 09:00 es la
# primera barra horaria de la sesión (incluye la apertura de las 09:30).
SESSION_CLOSE_HOUR = 15
SESSION_OPEN_HOUR = 9

PARAM_SPACE = {
    "n_tendencia": (10, 100, "int"),   # periodo de la media de tendencia larga
    "n_atr": (5, 30, "int"),           # periodo del ATR para el stop
    "stop_atr": (1.0, 5.0, "float"),   # múltiplo de ATR para el stop overnight
    "frac_rango": (0.5, 0.9, "float"), # fracción superior del rango a evitar
}


def indicators(df, n_tendencia, n_atr, stop_atr, frac_rango):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil de tendencia larga (confirmación de régimen alcista)
    sma = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # ATR clásico (rango verdadero) para dimensionar el stop overnight
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # Posición del cierre dentro del rango de su propia barra (0 = suelo,
    # 1 = techo). Sirve para detectar cierres "eufóricos" ya extendidos.
    range_ = high - low
    close_pos_in_range = (
        ((close - low) / range_)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    # Marcadores de barra fija (no parametrizados) de cierre/apertura de
    # la sesión de contado americana.
    session_close_flag = pd.Series(
        (df.index.hour == SESSION_CLOSE_HOUR).astype(int), index=df.index
    )
    session_open_flag = pd.Series(
        (df.index.hour == SESSION_OPEN_HOUR).astype(int), index=df.index
    )

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "close_pos_in_range": close_pos_in_range,
            "session_close_flag": session_close_flag,
            "session_open_flag": session_open_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_tendencia, n_atr, stop_atr, frac_rango):
    close = df["close"]

    ind = indicators(df, n_tendencia, n_atr, stop_atr, frac_rango)
    sma = ind["sma"]
    atr = ind["atr"]
    close_pos_in_range = ind["close_pos_in_range"]

    is_session_close = pd.Series(df.index.hour == SESSION_CLOSE_HOUR, index=df.index)
    is_session_open = pd.Series(df.index.hour == SESSION_OPEN_HOUR, index=df.index)

    # Régimen alcista (tendencia larga) y cierre que NO está en el tercio
    # (o fracción configurable) superior de su propio rango.
    trend_up = close > sma
    not_euphoric = close_pos_in_range < frac_rango

    entries = (is_session_close & trend_up & not_euphoric).fillna(False)

    # Estado "en posición" acotado por el máximo posible: desde la barra de
    # entrada hasta la barra de apertura de la siguiente sesión (antes de
    # aplicar el stop). Se construye solo con información pasada (ffill).
    raw_state = pd.Series(np.nan, index=df.index)
    raw_state[entries] = 1.0
    raw_state[is_session_open] = 0.0
    in_position_max = raw_state.ffill().fillna(0.0).astype(bool)

    # Precio y ATR de la entrada vigente, propagados solo hacia adelante
    # desde la barra de entrada (sin usar información futura).
    entry_price = close.where(entries).ffill()
    entry_atr = atr.where(entries).ffill()

    adverse_move = entry_price - close
    stop_triggered = (
        in_position_max
        & entry_atr.notna()
        & (adverse_move > stop_atr * entry_atr)
    ).fillna(False)

    # Salida programada (primera barra de la sesión siguiente) o stop por ATR.
    exits = (is_session_open | stop_triggered).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits