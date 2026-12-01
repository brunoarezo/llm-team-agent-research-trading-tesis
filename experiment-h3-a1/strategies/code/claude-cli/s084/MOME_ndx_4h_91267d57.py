import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow": (0, 4, "int"),            # dia de referencia semanal: 0=lunes ... 4=viernes
    "hour": (0, 23, "int"),          # hora objetivo, se ajusta a la hora de barra 4h mas cercana
    "lookback_bars": (5, 60, "int"), # barras de 4h para el retorno de momentum (~1 a 12 semanas)
    "sma_n": (10, 120, "int"),       # barras de 4h para la media movil de filtro de tendencia
}


def _reference_mask(df, dow, hour):
    # Ajusta 'hour' a la hora real mas cercana presente en el indice de barras
    # de 4h, para no depender de que el parametro coincida exactamente con la
    # rejilla horaria del dataset (evita que el filtro quede vacio siempre).
    idx_hours = df.index.hour
    valid_hours = np.unique(idx_hours)
    if len(valid_hours) == 0:
        snapped_hour = hour
    else:
        pos = np.argmin(np.abs(valid_hours.astype(int) - int(hour)))
        snapped_hour = valid_hours[pos]
    mask = (df.index.dayofweek == dow) & (idx_hours == snapped_hour)
    return pd.Series(mask, index=df.index)


def indicators(df, dow, hour, lookback_bars, sma_n):
    close = df["close"]

    momentum = close.pct_change(lookback_bars)
    sma = close.rolling(sma_n, min_periods=sma_n).mean()
    close_vs_sma = close - sma
    ref_bar = _reference_mask(df, dow, hour).astype(int)

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["sma"] = sma
    out["close_vs_sma"] = close_vs_sma
    out["ref_bar"] = ref_bar
    return out


def generate_signals(df, dow, hour, lookback_bars, sma_n):
    ind = indicators(df, dow, hour, lookback_bars, sma_n)

    close = df["close"]
    momentum = ind["momentum"]
    sma = ind["sma"]
    ref_bar = ind["ref_bar"].astype(bool)

    momentum_positive = (momentum > 0).fillna(False)
    above_sma = (close > sma).fillna(False)

    # Condicion de continuacion de momentum evaluada UNICAMENTE en la barra
    # de referencia semanal fija (mismo dia, misma hora). Fuera de esa barra
    # no se emite ninguna señal: la posicion se mantiene tal cual hasta la
    # siguiente evaluacion semanal.
    momentum_ok = momentum_positive & above_sma

    entries = (ref_bar & momentum_ok).fillna(False)
    exits = (ref_bar & (~momentum_ok)).fillna(False)

    return entries, exits