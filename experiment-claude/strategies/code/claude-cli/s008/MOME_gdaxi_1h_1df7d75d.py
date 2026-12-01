import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Constantes estructurales de la sesión europea (Xetra/DAX). No son parámetros
# libres de la estrategia: fijan qué barras horarias pertenecen a la sesión.
# Se asume timestamp de barra = inicio de la barra (barra "9:00" cubre 9:00-10:00).
# Sesión europea: 09:00 (apertura) a 17:00 (cierre), es decir barras de las
# horas 9,10,...,16, siendo la de las 16:00 la última barra de la sesión.
# ---------------------------------------------------------------------------
SESSION_START_HOUR = 9
SESSION_END_HOUR = 17

PARAM_SPACE = {
    "n_bars_open": (1, 6, "int"),      # nº de barras horarias del tramo de apertura (default conceptual: 2)
    "close_pos": (0.5, 0.9, "float"),  # posición mínima del cierre dentro del rango de apertura (default: 0.70)
    "min_range_atr": (0.1, 1.5, "float"),  # rango de apertura mínimo, en múltiplos de ATR
    "atr_period": (10, 40, "int"),     # periodo del ATR (default conceptual: 24)
}


def indicators(df, n_bars_open, close_pos, min_range_atr, atr_period):
    idx = df.index
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hours = pd.Series(idx.hour, index=idx)
    session_date = pd.Series(idx.date, index=idx)

    in_session = (hours >= SESSION_START_HOUR) & (hours < SESSION_END_HOUR)

    # --- ATR (24 barras por defecto) -> usa solo el cierre PREVIO ya cerrado ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # --- Tramo de apertura: barras [SESSION_START_HOUR, opening_hour_end] ---
    opening_hour_end = SESSION_START_HOUR + n_bars_open - 1
    is_opening_bar = in_session & (hours >= SESSION_START_HOUR) & (hours <= opening_hour_end)
    # Barra que CIERRA el tramo de apertura (dispara la decisión de entrada)
    is_opening_close_bar = in_session & (hours == opening_hour_end)
    # Última barra horaria de la sesión europea (cierre de sesión / salida)
    is_session_last_bar = in_session & (hours == SESSION_END_HOUR - 1)

    # hi_open/lo_open/close_open: agregados por día calendario, calculados
    # EXCLUSIVAMENTE sobre las barras del propio tramo de apertura (bars con
    # hour <= opening_hour_end). Como el propio "opening_hour_end" es la barra
    # que cierra el tramo, el agregado diario coincide exactamente con lo que
    # se conoce en el instante en que esa barra cierra: ninguna barra posterior
    # interviene en el cálculo.
    opening_high_by_day = high.where(is_opening_bar).groupby(session_date).max()
    opening_low_by_day = low.where(is_opening_bar).groupby(session_date).min()

    hi_open_fixed = pd.Series(np.nan, index=idx)
    lo_open_fixed = pd.Series(np.nan, index=idx)
    close_open_fixed = pd.Series(np.nan, index=idx)

    hi_open_fixed.loc[is_opening_close_bar] = session_date.loc[is_opening_close_bar].map(opening_high_by_day)
    lo_open_fixed.loc[is_opening_close_bar] = session_date.loc[is_opening_close_bar].map(opening_low_by_day)
    close_open_fixed.loc[is_opening_close_bar] = close.loc[is_opening_close_bar]

    # Propagamos (ffill) el valor fijado en la barra de cierre del tramo de
    # apertura hacia las barras siguientes DE LA MISMA SESIÓN (groupby por día
    # calendario evita que se filtre a la sesión siguiente). Antes de que el
    # tramo de apertura cierre, el valor queda en NaN: nunca se conoce por
    # adelantado dentro de su propia sesión.
    hi_open = hi_open_fixed.groupby(session_date).ffill()
    lo_open = lo_open_fixed.groupby(session_date).ffill()
    close_open = close_open_fixed.groupby(session_date).ffill()

    open_range = hi_open - lo_open
    close_pos_val = (close_open - lo_open) / open_range.replace(0, np.nan)

    # Cierre de la ÚLTIMA barra de la sesión europea (se fija exactamente en
    # esa barra). Un ffill GLOBAL (no limitado a la sesión) hace que, en
    # cualquier barra t, el valor disponible sea el del cierre de la última
    # sesión que YA HABÍA TERMINADO antes o en t: durante la sesión siguiente
    # (antes de que ella misma cierre) esto es precisamente "el cierre de la
    # última barra de la sesión europea ANTERIOR". No hay lookahead porque
    # ffill solo usa observaciones en t o anteriores.
    session_last_close_fixed = pd.Series(np.nan, index=idx)
    session_last_close_fixed.loc[is_session_last_bar] = close.loc[is_session_last_bar]
    prev_session_last_close = session_last_close_fixed.ffill()

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["hi_open"] = hi_open
    out["lo_open"] = lo_open
    out["close_open"] = close_open
    out["open_range"] = open_range
    out["close_pos_val"] = close_pos_val
    out["prev_session_last_close"] = prev_session_last_close
    out["in_session"] = in_session.astype(float)
    out["is_opening_close_bar"] = is_opening_close_bar.astype(float)
    out["is_session_last_bar"] = is_session_last_bar.astype(float)
    return out


def generate_signals(df, n_bars_open, close_pos, min_range_atr, atr_period):
    ind = indicators(df, n_bars_open, close_pos, min_range_atr, atr_period)
    close = df["close"]

    is_opening_close_bar = ind["is_opening_close_bar"] > 0.5
    is_session_last_bar = ind["is_session_last_bar"] > 0.5
    in_session = ind["in_session"] > 0.5

    valid = (
        ind["hi_open"].notna()
        & ind["lo_open"].notna()
        & ind["close_open"].notna()
        & ind["atr"].notna()
        & (ind["open_range"] > 0)
    )

    strong_open = ind["close_pos_val"] > close_pos
    continuation = ind["close_open"] > ind["prev_session_last_close"]
    range_filter = ind["open_range"] >= (min_range_atr * ind["atr"])

    entries = is_opening_close_bar & valid & strong_open & continuation & range_filter
    entries = entries.fillna(False).astype(bool)

    early_exit = in_session & ind["lo_open"].notna() & (close < ind["lo_open"])
    exits = (is_session_last_bar | early_exit).fillna(False).astype(bool)

    return entries, exits