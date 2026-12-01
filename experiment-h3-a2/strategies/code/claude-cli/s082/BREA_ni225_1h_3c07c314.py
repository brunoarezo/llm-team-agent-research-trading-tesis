import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 40, "int"),
    "k_gap": (0.2, 3.0, "float"),
    "k_tp": (0.5, 5.0, "float"),
    "k_sl": (0.5, 5.0, "float"),
    "session_open_hour": (0, 23, "int"),
}

# Duración aproximada (en horas) de la sesión de contado de Tokio (09:00-15:00 JST).
# Es un hecho estructural del mercado, no un parámetro a optimizar.
_SESSION_LEN_HOURS = 6


def _session_hours(session_open_hour):
    open_h = int(round(session_open_hour)) % 24
    close_h = (open_h + _SESSION_LEN_HOURS) % 24
    pre_close_h = (close_h - 1) % 24
    return open_h, pre_close_h


def _atr(df, atr_n):
    n = int(round(atr_n))
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def indicators(df, atr_n, k_gap, k_tp, k_sl, session_open_hour):
    open_h, pre_close_h = _session_hours(session_open_hour)
    hour = df.index.hour

    atr = _atr(df, atr_n)

    is_open_bar = pd.Series(hour == open_h, index=df.index)
    is_pre_close_bar = pd.Series(hour == pre_close_h, index=df.index)

    # Cierre de la última barra de la sesión de contado previa, propagado hacia
    # adelante solo con información pasada (ffill nunca mira al futuro). En una
    # barra de apertura is_pre_close_bar es False (horas distintas), así que el
    # ffill recoge automáticamente el último cierre de sesión ANTERIOR.
    session_close_marker = df["close"].where(is_pre_close_bar)
    prev_session_close = session_close_marker.ffill()

    desp = (df["close"] - prev_session_close) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["hour"] = hour.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    out["is_pre_close_bar"] = is_pre_close_bar.astype(float)
    out["prev_session_close"] = prev_session_close
    out["desp"] = desp
    return out


def generate_signals(df, atr_n, k_gap, k_tp, k_sl, session_open_hour):
    ind = indicators(df, atr_n, k_gap, k_tp, k_sl, session_open_hour)

    is_open_bar = ind["is_open_bar"] > 0.5
    is_pre_close_bar = ind["is_pre_close_bar"] > 0.5
    desp = ind["desp"]
    atr = ind["atr"]

    bar_bullish = df["close"] > df["open"]

    # Entrada: barra de apertura de la sesión de contado, con desplazamiento
    # nocturno alcista relevante (desp > k_gap) confirmado por una barra de
    # apertura también alcista (no reversora).
    entries = is_open_bar & desp.notna() & (desp > k_gap) & bar_bullish
    entries = entries.fillna(False)

    # Seguimiento causal, sin mirar al futuro, de la operación abierta más
    # reciente: se usa para expresar el TP/SL en múltiplos de ATR desde la
    # entrada y para saber si ya hay una posición abierta.
    trade_id = entries.cumsum()
    has_trade = trade_id > 0

    entry_price = df["close"].where(entries).ffill()
    entry_atr = atr.where(entries).ffill()

    move = df["close"] - entry_price
    tp_hit = has_trade & (move >= k_tp * entry_atr)
    sl_hit = has_trade & (move <= -k_sl * entry_atr)

    # Salida: fin de la ventana de sesión de contado del mismo día, o TP/SL
    # en múltiplos de ATR desde la entrada. Nunca se mantiene de un día para
    # otro.
    exits = has_trade & (is_pre_close_bar | tp_hit | sl_hit)
    exits = exits.fillna(False)

    return entries, exits