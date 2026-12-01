import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_slow": (50, 300, "int"),      # media de largo plazo que define la estructura
    "k": (3, 20, "int"),             # ventana de barras para medir el retroceso y el swing high previo
    "r_umbral": (0.5, 4.0, "float"), # profundidad mínima del retroceso, en múltiplos de ATR
    "atr_n": (5, 30, "int"),         # periodo del ATR usado para normalizar el retroceso
    "hold_max": (5, 60, "int"),      # máximo de barras en posición antes de forzar la salida
}


def indicators(df, n_slow, k, r_umbral, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media de largo plazo: define si la estructura de rango sigue intacta.
    sma_slow = close.rolling(n_slow).mean()

    # ATR clásico (True Range sobre barras cerradas), sin usar información futura.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Retorno acumulado (en precio) de las últimas k barras cerradas.
    cum_change_k = close - close.shift(k)

    # Máximo de las k barras previas a la barra actual (excluye la barra en curso),
    # usado como nivel de invalidación del retroceso para la salida.
    rolling_high_prev_k = high.shift(1).rolling(k).max()

    # Profundidad del retroceso normalizada por volatilidad (negativo = caída).
    pullback_in_atr = cum_change_k / atr.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "sma_slow": sma_slow,
            "atr": atr,
            "cum_change_k": cum_change_k,
            "pullback_in_atr": pullback_in_atr,
            "rolling_high_prev_k": rolling_high_prev_k,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_slow, k, r_umbral, atr_n, hold_max):
    ind = indicators(df, n_slow, k, r_umbral, atr_n, hold_max)
    close = df["close"]

    structure_intact = close > ind["sma_slow"]
    deep_pullback = ind["cum_change_k"] < (-r_umbral * ind["atr"])

    entries = (structure_intact & deep_pullback).fillna(False)

    # Salida 1: recuperación por encima del máximo previo (retroceso resuelto).
    exit_breakout = close > ind["rolling_high_prev_k"]

    # Salida 2: invalidación de estructura (se pierde la media de largo plazo).
    exit_invalidation = close < ind["sma_slow"]

    # Salida 3: límite de barras en posición, contado de forma causal desde
    # la última entrada observada (sin usar información futura).
    idx = np.arange(len(df))
    entry_positions = np.where(entries.to_numpy(), idx, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill().to_numpy()
    with np.errstate(invalid="ignore"):
        bars_since_entry = idx - last_entry_idx
        exit_hold = bars_since_entry >= hold_max
    exit_hold = pd.Series(np.where(np.isnan(last_entry_idx), False, exit_hold), index=df.index)

    exits = (exit_breakout.fillna(False) | exit_invalidation.fillna(False) | exit_hold)

    return entries.astype(bool), exits.astype(bool)