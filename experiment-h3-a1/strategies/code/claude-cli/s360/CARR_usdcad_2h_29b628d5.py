import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_bars": (10, 60, "int"),
    "lookback_bars": (5, 40, "int"),
    "retroceso_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 28, "int"),
    "hold_bars": (3, 30, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, tendencia_bars, lookback_bars, retroceso_atr, atr_period, hold_bars):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    sma_tendencia = close.rolling(tendencia_bars, min_periods=tendencia_bars).mean()
    atr = _atr(df, atr_period)

    # Máximo y mínimo de las barras PREVIAS (excluye la actual) para evitar look-ahead.
    rolling_max_prev = high.rolling(lookback_bars, min_periods=lookback_bars).max().shift(1)
    rolling_min_tendencia_prev = low.rolling(tendencia_bars, min_periods=tendencia_bars).min().shift(1)

    distancia_atr = (rolling_max_prev - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["rolling_max_prev"] = rolling_max_prev
    out["rolling_min_tendencia_prev"] = rolling_min_tendencia_prev
    out["distancia_atr"] = distancia_atr
    out["estructura_alcista"] = close > sma_tendencia
    out["retroceso_contenido"] = distancia_atr >= retroceso_atr
    out["sin_ruptura"] = low >= rolling_min_tendencia_prev
    return out


def generate_signals(df, tendencia_bars, lookback_bars, retroceso_atr, atr_period, hold_bars):
    ind = indicators(df, tendencia_bars, lookback_bars, retroceso_atr, atr_period, hold_bars)

    valid = ind["sma_tendencia"].notna() & ind["atr"].notna() & ind["rolling_max_prev"].notna() & ind["rolling_min_tendencia_prev"].notna()

    entries = (
        ind["estructura_alcista"]
        & ind["retroceso_contenido"]
        & ind["sin_ruptura"]
        & valid
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]
    rolling_max_prev = ind["rolling_max_prev"]

    in_position = False
    entry_idx = -1
    target_level = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_arr[i] > target_level or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_level = rolling_max_prev.iloc[i]

    return entries, exits