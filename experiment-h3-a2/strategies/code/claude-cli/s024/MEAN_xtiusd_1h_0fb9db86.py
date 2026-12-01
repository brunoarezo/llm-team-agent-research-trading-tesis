import pandas as pd
import numpy as np
import math

# --- Parámetros libres --------------------------------------------------
# session_length_asia   : nº de barras de 1h usadas como ventana retrospectiva
#                          para medir el movimiento y el volumen del tramo
#                          de baja liquidez (aprox. duración de la sesión
#                          asiática, pero se deja libre para no fijar un
#                          valor arbitrario).
# umbral_atr             : múltiplo del ATR diario (prorrateado) que debe
#                          perder el precio durante el tramo para considerar
#                          que hubo "agotamiento" por baja liquidez.
# vol_lookback_sessions   : nº de sesiones asiáticas previas usadas para el
#                          umbral de mediana de volumen (confirma delgadez).
# bars_after_london      : nº de barras de 1h tras la apertura de Londres
#                          que se mantiene la posición como máximo.
# recovery_pct           : fracción del tramo asiático perdido que, si se
#                          recupera, cierra la posición antes de tiempo.
#
# Constantes estructurales (no son parámetros libres porque definen la
# propia arquitectura horaria de la sesión, no un umbral de la tesis):
#   LONDON_OPEN_HOUR = 7 (UTC)  -> hora de apertura de la sesión de Londres
#   ATR_PERIOD_DAYS  = 20       -> ventana del ATR diario, tal como especifica la idea
#   STOP_ATR         = 0.8      -> múltiplo de ATR para el corte, tal como especifica la idea

PARAM_SPACE = {
    "session_length_asia": (6, 14, "int"),
    "umbral_atr": (0.3, 1.5, "float"),
    "vol_lookback_sessions": (10, 40, "int"),
    "bars_after_london": (2, 8, "int"),
    "recovery_pct": (0.3, 0.9, "float"),
}

LONDON_OPEN_HOUR = 7
ATR_PERIOD_DAYS = 20
STOP_ATR = 0.8


def _atr_daily_causal(df, atr_period):
    """ATR diario calculado solo con días ya cerrados (shift(1)) y
    propagado hacia adelante (ffill) sobre el índice horario. No usa
    información del día en curso."""
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    prev_close = daily["close"].shift(1)
    tr1 = daily["high"] - daily["low"]
    tr2 = (daily["high"] - prev_close).abs()
    tr3 = (daily["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=max(2, atr_period // 2)).mean()
    atr_lagged = atr.shift(1)  # solo disponible con datos hasta el día anterior
    atr_hourly = atr_lagged.reindex(df.index, method="ffill")
    return atr_hourly


def indicators(df, session_length_asia, umbral_atr, vol_lookback_sessions, bars_after_london, recovery_pct):
    close = df["close"]
    volume = df["volume"]
    hour = df.index.hour

    is_last_asian_bar = pd.Series(hour == (LONDON_OPEN_HOUR - 1) % 24, index=df.index)

    # ATR diario prorrateado a la duración del tramo (en unidades de precio)
    atr_hourly = _atr_daily_causal(df, ATR_PERIOD_DAYS)
    atr_session_price = atr_hourly * (session_length_asia / 24.0)

    # Movimiento de precio y volumen acumulados durante el tramo (ventana retrospectiva)
    price_change_asian = close - close.shift(session_length_asia)
    vol_session = volume.rolling(session_length_asia, min_periods=session_length_asia).sum()

    # Mediana de volumen de las últimas N sesiones asiáticas (solo evaluada
    # en los cierres de tramo asiático, usando exclusivamente sesiones previas)
    session_vol_vals = vol_session[is_last_asian_bar]
    vol_median_subseq = session_vol_vals.rolling(
        vol_lookback_sessions, min_periods=max(3, vol_lookback_sessions // 4)
    ).median().shift(1)
    vol_median_session = vol_median_subseq.reindex(df.index)

    umbral_precio = -umbral_atr * atr_session_price

    out = pd.DataFrame(
        {
            "hour": hour,
            "is_last_asian_bar": is_last_asian_bar,
            "atr_session_price": atr_session_price,
            "price_change_asian": price_change_asian,
            "vol_session": vol_session,
            "vol_median_session": vol_median_session,
            "umbral_precio": umbral_precio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, session_length_asia, umbral_atr, vol_lookback_sessions, bars_after_london, recovery_pct):
    close = df["close"]
    ind = indicators(df, session_length_asia, umbral_atr, vol_lookback_sessions, bars_after_london, recovery_pct)

    is_last_asian_bar = ind["is_last_asian_bar"].fillna(False)
    cond_a = ind["price_change_asian"] < ind["umbral_precio"]
    cond_b = ind["vol_session"] < ind["vol_median_session"]

    entries = (is_last_asian_bar & cond_a & cond_b).fillna(False)

    # --- Seguimiento causal de la operación abierta ---------------------
    grp = entries.cumsum()
    bars_since_entry = grp.groupby(grp).cumcount()
    has_open_trade = grp > 0

    entry_price = close.where(entries).ffill()
    asian_start_price = close.shift(session_length_asia).where(entries).ffill()
    atr_at_entry = ind["atr_session_price"].where(entries).ffill()

    recovery_target = entry_price + recovery_pct * (asian_start_price - entry_price)
    stop_price = entry_price - STOP_ATR * atr_at_entry

    in_window = (bars_since_entry >= 1) & (bars_since_entry <= bars_after_london)

    exit_time = has_open_trade & (bars_since_entry == bars_after_london)
    exit_recovery = has_open_trade & in_window & (close >= recovery_target)
    exit_stop = has_open_trade & in_window & (close <= stop_price)

    exits = (exit_time | exit_recovery | exit_stop).fillna(False)

    return entries, exits