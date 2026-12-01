import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: prima overnight en el Nikkei condicionada a debilidad de la
# sesión de contado japonesa.
#
# Se asume que el índice del DataFrame está en hora local de Osaka/Tokio y
# que las barras horarias solo existen durante el horario de negociación de
# contado (aprox. 09:00-15:00 JST). Bajo ese supuesto:
#   - la barra de las 09:00 es la primera barra de la sesión (apertura),
#   - la barra de las 14:00 es la última barra completa antes del cierre
#     de las 15:00 (cierre de la sesión de contado).
#
# Todo el cálculo es causal: el retorno de sesión se construye propagando
# hacia adelante (ffill) el cierre de la barra de apertura del mismo día,
# que siempre ocurrió ANTES que la barra de cierre de sesión.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ma_period": (50, 200, "int"),   # filtro de tendencia sobre el cierre
    "atr_period": (10, 40, "int"),   # ventana del ATR usado en el stop
    "hold_bars": (2, 12, "int"),     # nº de barras que se mantiene la posición
    "stop_atr": (1.0, 5.0, "float"), # múltiplo de ATR para el stop en contra
}

SESSION_OPEN_HOUR = 9
SESSION_CLOSE_HOUR = 14


def _session_return(df):
    """Retorno de la sesión de contado en curso, calculado de forma causal:
    cierre actual frente al cierre de la barra de apertura (09:00) del
    mismo día calendario, que ya está materializado en ese momento."""
    hour = df.index.hour
    day = pd.Series(df.index.normalize(), index=df.index)

    open_close = df["close"].where(hour == SESSION_OPEN_HOUR)
    # ffill dentro de cada día: solo usa valores pasados del mismo día.
    open_close_ffill = open_close.groupby(day).ffill()

    session_ret = df["close"] / open_close_ffill - 1.0
    return session_ret


def _atr(df, atr_period):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, ma_period, atr_period, hold_bars, stop_atr):
    close = df["close"]
    hour = df.index.hour

    ma = close.rolling(ma_period, min_periods=ma_period).mean()
    session_ret = _session_return(df)
    atr = _atr(df, atr_period)

    is_session_close_bar = hour == SESSION_CLOSE_HOUR

    raw_entry = (
        is_session_close_bar
        & (session_ret < 0)
        & (close > ma)
    ).fillna(False)

    idx_arr = np.arange(len(df))
    entry_idx = pd.Series(
        np.where(raw_entry.values, idx_arr, np.nan), index=df.index
    )
    entry_idx_ffill = entry_idx.ffill()
    bars_since_entry = idx_arr - entry_idx_ffill.values

    entry_price = close.where(raw_entry)
    # Propaga el precio de entrada solo mientras la posición sigue "viva"
    # (como máximo hold_bars barras hacia adelante) -> causal.
    entry_price_ffill = entry_price.ffill(limit=int(hold_bars))

    active = entry_idx_ffill.notna().values & (bars_since_entry >= 1) & (
        bars_since_entry <= hold_bars
    )

    stop_level = entry_price_ffill - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_ret
    out["ma"] = ma
    out["atr"] = atr
    out["entry_price"] = entry_price_ffill
    out["stop_level"] = stop_level
    out["bars_since_entry"] = pd.Series(bars_since_entry, index=df.index)
    out["active"] = pd.Series(active, index=df.index)
    out["raw_entry"] = raw_entry
    return out


def generate_signals(df, ma_period, atr_period, hold_bars, stop_atr):
    ind = indicators(df, ma_period, atr_period, hold_bars, stop_atr)

    entries = ind["raw_entry"].astype(bool)

    close = df["close"]
    active = ind["active"].astype(bool)
    bars_since = ind["bars_since_entry"]

    time_exit = active & (bars_since == hold_bars)
    stop_exit = active & (close < ind["stop_level"])

    exits = (time_exit | stop_exit).fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False)
    exits = exits.reindex(df.index).fillna(False)

    return entries, exits