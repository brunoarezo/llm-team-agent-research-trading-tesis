import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (10, 60, "int"),      # ventana de barras 4h para el máximo reciente
    "m_atr": (5, 30, "int"),            # ventana de barras 4h para el ATR
    "x_atr_mult": (0.2, 3.0, "float"),  # retroceso mínimo exigido, en múltiplos de ATR
    "h_max_barras": (2, 20, "int"),     # salida temporal máxima en barras desde la entrada
}


def indicators(df, n_lookback, m_atr, x_atr_mult, h_max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # ATR causal (Wilder simplificado con media móvil simple sobre TR)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(m_atr, min_periods=m_atr).mean()

    # Máximo reciente y retroceso materializado respecto al cierre actual
    rolling_max = high.rolling(n_lookback, min_periods=n_lookback).max()
    pullback = rolling_max - close
    pullback_ratio = pullback / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rolling_max"] = rolling_max
    out["atr"] = atr
    out["pullback"] = pullback
    out["pullback_ratio"] = pullback_ratio
    return out


def generate_signals(df, n_lookback, m_atr, x_atr_mult, h_max_barras):
    ind = indicators(df, n_lookback, m_atr, x_atr_mult, h_max_barras)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    prev_dow = dow.shift(1)  # causal: solo mira la barra anterior
    day_changed = dow != prev_dow

    # Primera barra del viernes tras el jueves: en ese instante ya se conoce
    # con certeza (sin mirar al futuro) el cierre completo del jueves, que es
    # la barra inmediatamente anterior (shift(1), pasado).
    first_bar_after_thursday = day_changed & (prev_dow == 3) & (dow == 4)

    # Primera barra tras el viernes: confirma que la sesión del viernes cerró.
    first_bar_after_friday = day_changed & (prev_dow == 4)

    # Retroceso materializado en el cierre del jueves (barra previa a la actual)
    pullback_prev = ind["pullback"].shift(1)
    atr_prev = ind["atr"].shift(1)
    retroceso_ok = (
        pullback_prev.notna()
        & atr_prev.notna()
        & (pullback_prev >= x_atr_mult * atr_prev)
    )

    entries = (first_bar_after_thursday & retroceso_ok).fillna(False).astype(bool)

    # Conteo de barras desde la última entrada (propagación causal del índice
    # de la última entrada conocida hacia adelante)
    pos = np.arange(len(df))
    entry_pos = pd.Series(np.where(entries.values, pos, np.nan), index=df.index)
    entry_pos = entry_pos.ffill()
    has_entry = entry_pos.notna()
    bars_since_entry = pos - entry_pos.values

    time_exit = has_entry & (bars_since_entry >= h_max_barras)
    exit_calendar = first_bar_after_friday & has_entry

    exits = (exit_calendar | time_exit).fillna(False).astype(bool)

    return entries, exits