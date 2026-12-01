import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (30, 250, "int"),
    "pullback_bars": (2, 8, "int"),
    "atr_len": (10, 40, "int"),
    "atr_mult": (0.5, 1.5, "float"),
    "hold_bars": (5, 30, "int"),
}


def indicators(df, sma_len, pullback_bars, atr_len, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(sma_len).mean()

    close_pb = close.shift(pullback_bars)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(atr_len).mean()
    atr_avg100 = atr.rolling(100).mean()

    max_pb = high.rolling(pullback_bars).max()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_pb"] = close_pb
    out["atr"] = atr
    out["atr_avg100"] = atr_avg100
    out["atr_ratio"] = atr / atr_avg100
    out["max_pb"] = max_pb
    return out


def generate_signals(df, sma_len, pullback_bars, atr_len, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(sma_len).mean()
    close_pb = close.shift(pullback_bars)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(atr_len).mean()
    atr_avg100 = atr.rolling(100).mean()

    uptrend = close > sma
    pullback = close < close_pb
    ordered_vol = atr < (atr_mult * atr_avg100)

    entries = (uptrend & pullback & ordered_vol).fillna(False)

    # Salida por resolución del retroceso: cierre supera el máximo de las
    # últimas `pullback_bars` barras (usando solo barras ya cerradas, previas
    # a la actual, excluyendo la barra actual del cálculo del máximo).
    max_pb_prior = high.shift(1).rolling(pullback_bars).max()
    pullback_resolved = (close > max_pb_prior).fillna(False)

    # Salida por tiempo máximo en posición: se calcula contando barras desde
    # cada entrada usando únicamente información pasada/presente.
    n = len(df)
    entries_arr = entries.to_numpy()
    time_exit = np.zeros(n, dtype=bool)
    bars_since_entry = -1
    for i in range(n):
        if entries_arr[i]:
            bars_since_entry = 0
        elif bars_since_entry >= 0:
            bars_since_entry += 1

        if bars_since_entry == hold_bars:
            time_exit[i] = True
            bars_since_entry = -1

    time_exit_series = pd.Series(time_exit, index=df.index)

    exits = (pullback_resolved | time_exit_series).fillna(False)

    return entries, exits